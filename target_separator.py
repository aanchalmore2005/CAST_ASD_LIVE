"""Post-session AV target-speaker extraction for CAST-ASD-Live.

This implementation follows the ClearerVoice-Studio AV_MossFormer2_TSE_16K
inference path:
  * network_wrapper("target_speaker_extraction", "AV_MossFormer2_TSE_16K")
  * 16 kHz mono audio, peak-normalized as in video_process.evaluate_network()
  * 25 fps visual reference
  * repository crop preprocessing: grayscale -> resize 224x224 -> center crop
    112x112 -> (frame/255 - 0.4161)/0.1688
  * official decode_one_audio_AV_MossFormer2_TSE_16K(), including its
    overlapping 3-second segmentation for longer recordings.

The model extracts ONE visually conditioned target at a time from the mixed
microphone signal. It is not a guaranteed multi-speaker source-separation
system; process each face independently and validate the resulting WAVs.
"""
from __future__ import annotations

import numpy as np
import torch
import cv2

SAMPLE_RATE = 16000
FPS = 25
MODEL_FRAME_SIZE = 224
MODEL_CROP_SIZE = 112
VISUAL_MEAN = 0.4161
VISUAL_STD = 0.1688
MAX_FRAME_GAP_SECONDS = 0.40

# Conservative signal-screen floors informed by the supplied two-minute run:
# Face_31 passed the old 0.005 relative floor while sounding nearly silent
# (measured relative RMS about 0.015). Passing these checks is not proof of
# intelligibility or speaker purity.
MIN_OUTPUT_RMS = 1.0e-4
MIN_OUTPUT_PEAK = 1.0e-3
MIN_RELATIVE_RMS = 0.02
EVENT_PADDING_SECONDS = 0.20
FADE_SECONDS = 0.025


class AVMossFormer2Separator:
    def __init__(self):
        try:
            from clearvoice.network_wrapper import network_wrapper
            from clearvoice.utils.decode import (
                decode_one_audio_AV_MossFormer2_TSE_16K,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not import ClearVoice AV-MossFormer2 TSE. "
                "Check that clearvoice==0.1.2 is installed in this environment."
            ) from exc

        self.decode = decode_one_audio_AV_MossFormer2_TSE_16K
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.set_device(0)

        print("\nLoading ClearerVoice AV-MossFormer2 TSE model/checkpoint...")
        self.network = network_wrapper()(
            "target_speaker_extraction",
            "AV_MossFormer2_TSE_16K",
        )
        # network_wrapper.__call__ returns CLS_AV_MossFormer2_TSE_16K.
        self.model = self.network.model
        self.args = self.network.args
        self.args.device = self.device
        self.args.sampling_rate = SAMPLE_RATE

        # These values are also the official repository YAML settings.
        self.args.one_time_decode_length = 3
        self.args.decode_window = 3

        self.model = self.model.to(self.device).eval()
        print("AV-MossFormer2 TSE initialized on", self.device)
        print("Visual input: ClearerVoice full-face grayscale center crop (112x112)")
        print("Decoder: official ClearerVoice 3-second overlapping inference")

    @staticmethod
    def _as_audio_array(result, expected_length):
        if isinstance(result, dict):
            for key in ("audio", "estimate", "estimated_audio", "output"):
                if key in result:
                    result = result[key]
                    break
            else:
                raise RuntimeError(
                    "TSE returned a dictionary without a recognized audio key."
                )

        if isinstance(result, (tuple, list)):
            if not result:
                raise RuntimeError("TSE returned an empty tuple/list.")
            result = result[0]

        if torch.is_tensor(result):
            result = result.detach().float().cpu().numpy()

        original_shape = np.asarray(result).shape
        output = np.asarray(result, dtype=np.float32).squeeze()

        if output.ndim != 1:
            raise RuntimeError(
                f"Unexpected TSE output shape {original_shape}; expected mono audio."
            )
        if not np.isfinite(output).all():
            raise RuntimeError("TSE output contains NaN or Inf.")

        if len(output) < expected_length:
            output = np.pad(output, (0, expected_length - len(output)))
        return output[:expected_length]

    @staticmethod
    def _prepare_visual_112(frame_images):
        """Apply the exact evaluate_network() grayscale/resize/center-crop steps."""
        processed = []
        for frame in frame_images:
            image = np.asarray(frame)

            if image.ndim == 2:
                gray = image.astype(np.uint8, copy=False)
            elif image.ndim == 3 and image.shape[2] == 3:
                gray = cv2.cvtColor(
                    image.astype(np.uint8, copy=False),
                    cv2.COLOR_BGR2GRAY,
                )
            else:
                raise ValueError(
                    "Expected stored TSE frames as BGR [N,224,224,3] or "
                    f"grayscale frames; received {image.shape}."
                )

            gray = cv2.resize(
                gray,
                (MODEL_FRAME_SIZE, MODEL_FRAME_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
            # Exact crop used by ClearerVoice-Studio video_process.evaluate_network.
            gray = gray[
                112 - 56:112 + 56,
                112 - 56:112 + 56,
            ]
            if gray.shape != (MODEL_CROP_SIZE, MODEL_CROP_SIZE):
                raise RuntimeError(
                    f"Unexpected ClearerVoice visual crop shape: {gray.shape}"
                )
            processed.append(gray)

        return np.asarray(processed, dtype=np.uint8)

    @staticmethod
    def _resample_visual_25fps(
        frame_times,
        frame_images,
        clip_start,
        target_frames,
    ):
        """Map captured face crops onto the exact 25-fps audio timeline.

        App frame_times are already seconds relative to recorder.started_at.
        Do NOT subtract the monotonic session_start again.
        """
        if target_frames <= 0:
            return np.zeros(
                (0, MODEL_CROP_SIZE, MODEL_CROP_SIZE),
                dtype=np.uint8,
            )

        times = np.asarray(frame_times, dtype=np.float64).reshape(-1)
        images = list(frame_images)

        if len(times) == 0 or len(images) == 0:
            return np.full(
                (target_frames, MODEL_CROP_SIZE, MODEL_CROP_SIZE),
                110,
                dtype=np.uint8,
            )

        if len(times) != len(images):
            raise ValueError(
                f"Visual timestamp/frame count mismatch: {len(times)} vs {len(images)}"
            )

        valid = np.isfinite(times)
        times = times[valid]
        images = [img for img, keep in zip(images, valid) if keep]
        if len(times) == 0:
            return np.full(
                (target_frames, MODEL_CROP_SIZE, MODEL_CROP_SIZE),
                110,
                dtype=np.uint8,
            )

        order = np.argsort(times)
        times = times[order]
        images = [images[i] for i in order]

        # Remove duplicate timestamps, retaining the first frame.
        keep = np.concatenate(([True], np.diff(times) > 1.0e-6))
        times = times[keep]
        images = [img for img, keep_item in zip(images, keep) if keep_item]

        visual_112 = AVMossFormer2Separator._prepare_visual_112(images)
        relative_times = times - float(clip_start)
        grid = np.arange(target_frames, dtype=np.float64) / FPS

        right = np.searchsorted(relative_times, grid, side="left")
        right = np.clip(right, 0, len(relative_times) - 1)
        left = np.clip(right - 1, 0, len(relative_times) - 1)

        choose_left = (
            np.abs(grid - relative_times[left])
            <= np.abs(relative_times[right] - grid)
        )
        nearest = np.where(choose_left, left, right)
        distances = np.abs(relative_times[nearest] - grid)

        sampled = visual_112[nearest].copy()

        # ClearerVoice's original face tracker interpolates detections across
        # short detector dropouts (up to numFailedDet=10 frames). For larger
        # gaps, use the neutral padded value rather than a stale face image.
        sampled[distances > MAX_FRAME_GAP_SECONDS] = 110
        return sampled

    @staticmethod
    def _build_event_mask(length, clip_start, speaker_events):
        mask = np.zeros(length, dtype=np.float32)
        for event in speaker_events:
            start = float(event.get("start_seconds", 0.0))
            end = float(event.get("end_seconds", 0.0))
            if end <= start:
                continue

            start -= clip_start
            end -= clip_start
            start = max(0.0, start - EVENT_PADDING_SECONDS)
            end = max(0.0, end + EVENT_PADDING_SECONDS)

            s = max(0, min(length, int(round(start * SAMPLE_RATE))))
            e = max(0, min(length, int(round(end * SAMPLE_RATE))))
            if e > s:
                mask[s:e] = 1.0

        # Short fades prevent clicks at CAST-ASD event boundaries.
        fade = max(1, int(FADE_SECONDS * SAMPLE_RATE))
        active = np.flatnonzero(mask > 0)
        if active.size == 0:
            return mask

        # Apply fades to each contiguous active region.
        changes = np.diff(np.pad(mask.astype(np.int8), (1, 1)))
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        for start, end in zip(starts, ends):
            width = min(fade, max(0, (end - start) // 2))
            if width:
                mask[start:start + width] *= np.linspace(
                    0.0, 1.0, width, endpoint=False, dtype=np.float32
                )
                mask[end - width:end] *= np.linspace(
                    1.0, 0.0, width, endpoint=False, dtype=np.float32
                )
        return mask

    def extract(
        self,
        mixture,
        frame_times,
        frame_images,
        speaker_events,
        face_id,
        audio_start_time=0.0,
    ):
        """Extract one visible target and return a session-length waveform.

        `frame_times` are session-relative seconds (the app computes
        timestamp = monotonic_now - recorder.started_at). `audio_start_time`
        is retained for call compatibility but is intentionally not subtracted.
        """
        mixture = np.asarray(mixture, dtype=np.float32).reshape(-1)
        if mixture.size == 0:
            return np.zeros(0, dtype=np.float32), {
                "face_id": int(face_id),
                "accepted": False,
                "reason": "empty_microphone_audio",
            }
        if not speaker_events:
            return np.zeros_like(mixture), {
                "face_id": int(face_id),
                "accepted": False,
                "reason": "no_CAST_ASD_speaker_events",
            }
        if len(frame_times) == 0 or len(frame_images) == 0:
            return np.zeros_like(mixture), {
                "face_id": int(face_id),
                "accepted": False,
                "reason": "no_face_video_frames",
            }

        times = np.asarray(frame_times, dtype=np.float64).reshape(-1)
        if len(times) != len(frame_images):
            raise ValueError("frame_times and frame_images lengths differ.")

        # The visual track defines the audio interval for this face, matching
        # ClearerVoice's crop_video(): audio is cut to the face-track duration.
        clip_start = max(0.0, float(np.min(times)))
        clip_end = min(
            len(mixture) / SAMPLE_RATE,
            float(np.max(times)) + (1.0 / FPS),
        )
        start_sample = max(0, int(round(clip_start * SAMPLE_RATE)))
        end_sample = min(
            len(mixture),
            int(round(clip_end * SAMPLE_RATE)),
        )
        if end_sample <= start_sample:
            return np.zeros_like(mixture), {
                "face_id": int(face_id),
                "accepted": False,
                "reason": "face_track_has_no_audio_overlap",
            }

        track_audio = mixture[start_sample:end_sample].copy()
        track_duration = len(track_audio) / SAMPLE_RATE
        target_frames = int(len(track_audio) / SAMPLE_RATE * FPS)
        if target_frames <= 0:
            return np.zeros_like(mixture), {
                "face_id": int(face_id),
                "accepted": False,
                "reason": "face_track_too_short",
            }

        visual = self._resample_visual_25fps(
            times,
            frame_images,
            clip_start,
            target_frames,
        )

        # The official ClearerVoice evaluate_network() always peak-normalizes
        # the cropped mixture before calling its decoder.
        input_peak = float(np.max(np.abs(track_audio)))
        if not np.isfinite(input_peak) or input_peak <= 1.0e-8:
            return np.zeros_like(mixture), {
                "face_id": int(face_id),
                "accepted": False,
                "reason": "silent_face_track_audio",
            }

        normalized_audio = track_audio / input_peak
        audio_input = normalized_audio.astype(np.float32, copy=False)[None, :]
        visual_input = (
            (visual.astype(np.float32) / 255.0 - VISUAL_MEAN) / VISUAL_STD
        ).astype(np.float32, copy=False)[None, :, :, :]

        print(
            f"\nFace {face_id}: official AV-TSE input "
            f"{track_duration:.2f}s audio, {target_frames} visual frames "
            f"({visual_input.shape[2]}x{visual_input.shape[3]})."
        )

        with torch.inference_mode():
            decoded = self.decode(
                self.model,
                (audio_input, visual_input),
                self.args,
            )

        separated_normalized = self._as_audio_array(
            decoded, len(track_audio)
        )
        # Restore the original microphone peak scale after inference.
        separated_track = separated_normalized * input_peak

        # Match ClearerVoice-Studio evaluate_network(): export the complete
        # AV-MossFormer2 estimate for this face-track clip. The repository
        # does not apply CAST-ASD event gating to the decoded waveform.
        #
        # CAST-ASD events are retained below only for diagnostics. Applying
        # a sparse event mask here would zero most of the track and can make
        # the exported speaker WAV sound blank or fragmented.
        event_mask = self._build_event_mask(
            len(track_audio),
            clip_start,
            speaker_events,
        )
        active = event_mask > 0
        output = np.zeros_like(mixture)
        output[start_sample:end_sample] = separated_track

        input_event = track_audio[active]
        raw_event_output = separated_track[active]
        outside = ~active

        def rms(values):
            values = np.asarray(values, dtype=np.float32)
            if values.size == 0:
                return 0.0
            return float(np.sqrt(np.mean(np.square(values)) + 1e-12))

        input_track_rms = rms(track_audio)
        input_event_rms = rms(input_event)
        raw_output_rms = rms(separated_track)
        raw_event_output_rms = rms(raw_event_output)
        raw_non_event_output_rms = rms(separated_track[outside])
        event_to_non_event_rms_ratio = (
            raw_event_output_rms / max(raw_non_event_output_rms, 1e-12)
        )
        output_peak = (
            float(np.max(np.abs(separated_track)))
            if separated_track.size else 0.0
        )
        relative_rms = raw_output_rms / max(input_track_rms, 1e-12)
        minimum_required_rms = max(
            MIN_OUTPUT_RMS,
            input_track_rms * MIN_RELATIVE_RMS,
        )
        input_output_corr = 0.0
        if (
            input_event.size > 8
            and float(np.std(input_event)) > 1e-8
            and float(np.std(raw_event_output)) > 1e-8
        ):
            input_output_corr = float(
                np.corrcoef(input_event, raw_event_output)[0, 1]
            )

        accepted = (
            np.isfinite(separated_track).all()
            and raw_output_rms >= minimum_required_rms
            and output_peak >= MIN_OUTPUT_PEAK
        )

        metrics = {
            "face_id": int(face_id),
            "accepted": bool(accepted),
            "reason": (
                "passed_full_track_signal_checks_only_not_speaker_purity"
                if accepted
                else "full_track_output_below_signal_floor"
            ),
            "visual_reference": "ClearerVoice_official_full_face_center_crop_112",
            "visual_input_shape": list(visual_input.shape),
            "audio_input_peak_before_normalization": input_peak,
            "face_track_start_seconds": round(clip_start, 4),
            "face_track_end_seconds": round(clip_end, 4),
            "face_track_seconds": round(track_duration, 3),
            "visual_frames": int(target_frames),
            "event_mask_active_seconds": round(
                float(np.count_nonzero(active) / SAMPLE_RATE), 3
            ),
            "mixture_track_rms": input_track_rms,
            "mixture_event_rms": input_event_rms,
            "model_output_track_rms": raw_output_rms,
            "model_output_event_rms": raw_event_output_rms,
            "model_output_non_event_rms": raw_non_event_output_rms,
            "event_to_non_event_output_rms_ratio": event_to_non_event_rms_ratio,
            "exported_full_track_rms": raw_output_rms,
            "exported_full_track_peak": output_peak,
            "relative_rms": relative_rms,
            "input_to_raw_output_event_correlation": input_output_corr,
            "event_mask_active_fraction": float(np.mean(active)),
            "event_count": len(speaker_events),
            "event_intervals_seconds": [
                {
                    "start": round(float(e.get("start_seconds", 0.0)), 4),
                    "end": round(float(e.get("end_seconds", 0.0)), 4),
                }
                for e in speaker_events
            ],
            "minimum_output_rms": minimum_required_rms,
            "minimum_output_peak": MIN_OUTPUT_PEAK,
            "minimum_relative_rms": MIN_RELATIVE_RMS,
            "cast_event_mask_applied_to_export": False,
            "export_matches_repository_full_track_behavior": True,
            "signal_screen_is_not_intelligibility_validation": True,
            "speaker_purity_verified": False,
            "acceptance_is_signal_level_only": True,
            "high_input_output_correlation_can_indicate_mixture_passthrough": (
                input_output_corr >= 0.98
            ),
            "decoder": "decode_one_audio_AV_MossFormer2_TSE_16K",
            "decoder_window_seconds": 3,
            "decoder_uses_repository_overlap": True,
            "timestamps_are_session_relative": True,
        }

        if accepted:
            print(
                f"Face {face_id}: extracted output passed conservative signal screening "
                f"(full-track RMS={raw_output_rms:.6f}, peak={output_peak:.6f})."
            )
        else:
            print(
                f"Face {face_id}: output rejected by signal screen "
                f"(full-track RMS={raw_output_rms:.6f}, peak={output_peak:.6f})."
            )

        return output, metrics
