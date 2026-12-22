from __future__ import annotations

import os
import sys
import cv2
import json
import time
import threading
import traceback

from pathlib import Path
from collections import deque, defaultdict
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch

from target_separator import AVMossFormer2Separator

# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "models" / "CAST-ASD"
CHECKPOINT = REPO / "weights" / "msdwild_cast.ckpt"
CONFIG = REPO / "configs" / "msdwild" / "cast.yaml"
YUNET_MODEL = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
OUTPUT_DIR = ROOT / "exports"

SAMPLE_RATE = 16000
FACE_SIZE = 112

CAMERA_INDEX = 0
CAMERA_FPS = 25
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

WINDOW_SECONDS = 3
INFERENCE_INTERVAL = 1.0

SPEAKING_THRESHOLD = 0.25
RELEASE_THRESHOLD = 0.25
CONFIDENCE_ALPHA = 0.45
SPEAKER_RELEASE_SECONDS = 1.5
MIN_FACE_PRESENCE = 0.25

# Expire stale identities by elapsed time, not processed-frame count.
TRACK_MAX_MISSING_SECONDS = 1.25
TRACK_IOU_THRESHOLD = 0.02
TRACK_CENTER_DISTANCE = 0.65
TRACK_MAX_SIZE_RATIO = 2.5
TRACK_MAX_MATCH_COST = 0.88

ENABLE_LOW_LIGHT_ENHANCEMENT = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# ============================================================
# VALIDATE PATHS AND IMPORT CAST-ASD
# ============================================================

for required_path in (REPO, CHECKPOINT, CONFIG, YUNET_MODEL):
    if not required_path.exists():
        raise FileNotFoundError(f"Required file not found: {required_path}")

os.chdir(REPO)
sys.path.insert(0, str(REPO))

from cast_asd.config import load_config
from cast_asd.tasks.scene_asd_task import SceneASDTask
from cast_asd.data.media import normalize_waveform


# ============================================================
# LOAD CAST-ASD
# ============================================================

def load_cast_asd():
    print("\nLoading CAST-ASD configuration...")
    cfg = load_config(str(CONFIG), "asd")
    cfg["evaluation"]["rttm_dir"] = None
    cfg["evaluation"]["dump_scores"] = False

    print("Loading pretrained checkpoint...")
    task = SceneASDTask.load_from_checkpoint(
        str(CHECKPOINT),
        cfg=cfg,
        map_location="cpu",
        strict=True,
    )

    model = getattr(task, "model", None)
    if model is None:
        raise RuntimeError("SceneASDTask does not expose task.model.")

    model = model.to(DEVICE).eval()

    print("\nCAST-ASD loaded successfully.")
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("Model parameters:", sum(p.numel() for p in model.parameters()))
    print("Speaking threshold:", SPEAKING_THRESHOLD)
    print("Release threshold:", RELEASE_THRESHOLD)
    return model


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def enhance_low_light(frame):
    if not ENABLE_LOW_LIGHT_ENHANCEMENT:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_SIZE,
    )
    enhanced = cv2.merge((clahe.apply(lightness), channel_a, channel_b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def crop_face(frame, bbox):
    """Create the full-face grayscale crop used by CAST-ASD."""
    blank = np.full((FACE_SIZE, FACE_SIZE), 128, dtype=np.uint8)
    x, y, w, h = bbox
    x1, y1 = int(x), int(y)
    x2, y2 = int(x + w), int(y + h)

    if x1 >= x2 or y1 >= y2:
        return blank

    height, width = frame.shape[:2]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    size = max(x2 - x1, y2 - y1, 2)
    half = size // 2
    x1s, y1s = cx - half, cy - half
    x2s, y2s = x1s + size, y1s + size

    x1c, y1c = max(0, x1s), max(0, y1s)
    x2c, y2c = min(width, x2s), min(height, y2s)
    if x1c >= x2c or y1c >= y2c:
        return blank

    face = cv2.cvtColor(
        frame[y1c:y2c, x1c:x2c],
        cv2.COLOR_BGR2GRAY,
    )
    face = cv2.copyMakeBorder(
        face,
        y1c - y1s,
        y2s - y2c,
        x1c - x1s,
        x2s - x2c,
        cv2.BORDER_CONSTANT,
        value=128,
    )
    return cv2.resize(
        face,
        (FACE_SIZE, FACE_SIZE),
        interpolation=cv2.INTER_AREA,
    )


def crop_tse_face(frame, bbox, crop_scale=0.40):
    """
    Reproduce ClearerVoice-Studio video_process.crop_video() geometry.

    The repository pads around the tracked full-face box, expands the crop
    by crop_scale=0.40, and writes a 224x224 color frame. Its evaluate_network()
    then converts that frame to grayscale, resizes to 224x224, and takes the
    center 112x112 crop before normalization.
    """
    x, y, w, h = map(float, bbox)
    if w <= 1 or h <= 1:
        return np.full((224, 224, 3), 110, dtype=np.uint8)

    bs = max(h, w) / 2.0
    bsi = max(1, int(bs * (1.0 + 2.0 * crop_scale)))

    # Match the repository's constant-value image padding.
    padded = cv2.copyMakeBorder(
        frame,
        bsi, bsi, bsi, bsi,
        cv2.BORDER_CONSTANT,
        value=(110, 110, 110),
    )

    my = (y + h / 2.0) + bsi
    mx = (x + w / 2.0) + bsi

    y1 = max(0, int(my - bs))
    y2 = min(padded.shape[0], int(my + bs * (1.0 + 2.0 * crop_scale)))
    x1 = max(0, int(mx - bs * (1.0 + crop_scale)))
    x2 = min(padded.shape[1], int(mx + bs * (1.0 + crop_scale)))

    if x1 >= x2 or y1 >= y2:
        return np.full((224, 224, 3), 110, dtype=np.uint8)

    crop = padded[y1:y2, x1:x2]
    if crop.size == 0:
        return np.full((224, 224, 3), 110, dtype=np.uint8)

    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)


# ============================================================
# FACE TRACKING
# ============================================================

def box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def center_distance(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    acx, acy = ax + aw / 2, ay + ah / 2
    bcx, bcy = bx + bw / 2, by + bh / 2
    dist = np.hypot(acx - bcx, acy - bcy)
    scale = max(np.sqrt(aw * ah), np.sqrt(bw * bh), 1.0)
    return float(dist / scale)


class FaceTracker:
    """Time-based one-to-one face association with short stale-track expiry."""

    def __init__(self, max_missing_seconds=TRACK_MAX_MISSING_SECONDS):
        self.next_id = 1
        self.tracks = {}
        self.max_missing_seconds = float(max_missing_seconds)

    @staticmethod
    def _predict(track, now_seconds):
        x, y, w, h = track["bbox"]
        vx, vy = track.get("velocity", (0.0, 0.0))
        elapsed = max(0.0, float(now_seconds) - track["last_seen_seconds"])
        return (x + vx * elapsed, y + vy * elapsed, w, h)

    @staticmethod
    def _pair_cost(predicted, detection):
        overlap = box_iou(predicted, detection)
        distance = center_distance(predicted, detection)
        old_area = max(float(predicted[2]) * float(predicted[3]), 1.0)
        new_area = max(float(detection[2]) * float(detection[3]), 1.0)
        size_ratio = max(old_area, new_area) / min(old_area, new_area)
        if size_ratio > TRACK_MAX_SIZE_RATIO:
            return None
        if overlap < TRACK_IOU_THRESHOLD and distance > TRACK_CENTER_DISTANCE:
            return None
        return float(
            0.58 * (1.0 - overlap)
            + 0.34 * min(distance / TRACK_CENTER_DISTANCE, 1.5)
            + 0.08 * min(abs(np.log(size_ratio)), 1.5)
        )

    def update(self, detections, now_seconds):
        now_seconds = float(now_seconds)
        detections = [tuple(map(float, box)) for box in detections]

        # Remove stale tracks before association; never reconnect a new face
        # to an identity that disappeared for a long interval.
        for track_id in list(self.tracks):
            age = now_seconds - self.tracks[track_id]["last_seen_seconds"]
            if age > self.max_missing_seconds:
                del self.tracks[track_id]

        track_ids = list(self.tracks)
        assignments = {}
        used_tracks, used_detections = set(), set()

        if track_ids and detections:
            costs = np.full((len(track_ids), len(detections)), 1.0e6, dtype=np.float64)
            for row, track_id in enumerate(track_ids):
                predicted = self._predict(self.tracks[track_id], now_seconds)
                for col, detection in enumerate(detections):
                    value = self._pair_cost(predicted, detection)
                    if value is not None:
                        costs[row, col] = value

            try:
                from scipy.optimize import linear_sum_assignment
                rows, cols = linear_sum_assignment(costs)
                pairs = list(zip(rows.tolist(), cols.tolist()))
            except Exception:
                candidates = [
                    (costs[r, c], r, c)
                    for r in range(costs.shape[0])
                    for c in range(costs.shape[1])
                    if costs[r, c] < 1.0e5
                ]
                candidates.sort(key=lambda item: item[0])
                pairs = [(r, c) for _, r, c in candidates]

            for row, col in pairs:
                if costs[row, col] >= TRACK_MAX_MATCH_COST:
                    continue
                track_id = track_ids[row]
                if track_id in used_tracks or col in used_detections:
                    continue

                track = self.tracks[track_id]
                old, new = track["bbox"], detections[col]
                old_center = (old[0] + old[2] / 2, old[1] + old[3] / 2)
                new_center = (new[0] + new[2] / 2, new[1] + new[3] / 2)
                elapsed = max(now_seconds - track["last_seen_seconds"], 1e-3)
                measured = (
                    (new_center[0] - old_center[0]) / elapsed,
                    (new_center[1] - old_center[1]) / elapsed,
                )
                previous = track.get("velocity", (0.0, 0.0))
                track["velocity"] = (
                    0.70 * previous[0] + 0.30 * measured[0],
                    0.70 * previous[1] + 0.30 * measured[1],
                )
                track["bbox"] = new
                track["last_seen_seconds"] = now_seconds
                track["matched_frames"] = track.get("matched_frames", 0) + 1
                assignments[col] = track_id
                used_tracks.add(track_id)
                used_detections.add(col)

        for det_index, detection in enumerate(detections):
            if det_index not in used_detections:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {
                    "bbox": detection,
                    "last_seen_seconds": now_seconds,
                    "velocity": (0.0, 0.0),
                    "matched_frames": 1,
                }
                assignments[det_index] = track_id
                used_tracks.add(track_id)

        return assignments


# ============================================================
# MICROPHONE RECORDER
# ============================================================

class AudioRecorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.chunks = deque()
        self.chunk_end_times = deque()
        self.all_audio = []
        self.chunk_samples = 0
        self.total_samples = 0
        self.stream = None
        self.started_at = None
        self.first_callback_at = None
        self.audio_origin_time = None

    def callback(self, indata, frames, timing, status):
        if status:
            print("Microphone status:", status)
        chunk = indata[:, 0].copy()
        callback_time = time.monotonic()

        with self.lock:
            if self.first_callback_at is None:
                self.first_callback_at = callback_time
                self.audio_origin_time = callback_time - len(chunk) / SAMPLE_RATE

            self.chunks.append(chunk)
            self.total_samples += len(chunk)
            # Sample-count timing avoids callback scheduling jitter.
            self.chunk_end_times.append(self.total_samples / SAMPLE_RATE)
            self.all_audio.append(chunk)
            self.chunk_samples += len(chunk)

            maximum = int((WINDOW_SECONDS + 2) * SAMPLE_RATE)
            while self.chunks and self.chunk_samples > maximum:
                removed = self.chunks.popleft()
                self.chunk_end_times.popleft()
                self.chunk_samples -= len(removed)

    def start(self):
        self.started_at = time.monotonic()
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self.callback,
            blocksize=1024,
        )
        self.stream.start()
        print("Microphone recording started.")

    def wait_for_audio_clock(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if self.audio_origin_time is not None:
                    return self.audio_origin_time
            time.sleep(0.01)
        raise RuntimeError(
            "Microphone did not deliver an audio callback. Check Windows "
            "Settings > System > Sound > Input and the selected microphone."
        )

    def latest_with_end_time(self, seconds):
        required = int(seconds * SAMPLE_RATE)
        with self.lock:
            if not self.chunks:
                return np.zeros(0, dtype=np.float32), None
            audio = np.concatenate(list(self.chunks))
            end_time = float(self.chunk_end_times[-1])
        return audio[-required:].copy(), end_time

    def latest(self, seconds):
        audio, _ = self.latest_with_end_time(seconds)
        return audio

    def full_recording(self):
        with self.lock:
            if not self.all_audio:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self.all_audio).copy()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()


# ============================================================
# CAST-ASD SCENE INFERENCE -- KEEP SCENE GROUPING
# ============================================================

def sample_timestamped_history(
    history, start_time, end_time, fps=CAMERA_FPS
):
    """Resample irregular camera observations to an exact fixed-FPS window."""
    if not history:
        return None, 0.0

    times = np.asarray(
        [item[0] for item in history],
        dtype=np.float64,
    )
    grid = np.linspace(
        start_time,
        end_time,
        int(round((end_time - start_time) * fps)),
        endpoint=False,
        dtype=np.float64,
    )

    indices = np.searchsorted(times, grid, side="left")
    right = np.clip(indices, 0, len(times) - 1)
    left = np.clip(indices - 1, 0, len(times) - 1)
    choose_left = (
        np.abs(grid - times[left]) <= np.abs(times[right] - grid)
    )
    nearest = np.where(choose_left, left, right)
    distances = np.abs(times[nearest] - grid)

    sampled = []
    present_count = 0
    for idx, distance in zip(nearest, distances):
        if distance > 0.20:
            sampled.append(
                np.full((FACE_SIZE, FACE_SIZE), 128, dtype=np.uint8)
            )
        else:
            sampled.append(history[int(idx)][1])
            present_count += int(history[int(idx)][2])

    return sampled, present_count / max(len(grid), 1)


@torch.inference_mode()
def infer_speakers(model, audio_np, face_tracks, fps):
    if len(audio_np) == 0 or not face_tracks:
        return {}

    track_ids = list(face_tracks.keys())
    visual_array = np.stack([
        np.stack(face_tracks[track_id])
        for track_id in track_ids
    ])
    visual = torch.from_numpy(
        visual_array.astype(np.uint8, copy=False)
    ).to(DEVICE)

    num_tracks = len(track_ids)
    num_frames = visual.shape[1]

    waveform = torch.from_numpy(
        audio_np.astype(np.float32, copy=False)
    ).unsqueeze(0)
    waveform, _ = normalize_waveform(waveform)
    waveform = waveform.unsqueeze(1).to(DEVICE)

    audio_length = waveform.shape[-1]
    scene = {
        "index": torch.zeros(
            num_tracks, dtype=torch.long, device=DEVICE
        ),
        "slot": torch.arange(
            num_tracks, dtype=torch.long, device=DEVICE
        ),
        "mask": torch.ones(
            (1, num_tracks), dtype=torch.bool, device=DEVICE
        ),
        "audio_lengths": torch.tensor(
            [audio_length], dtype=torch.long, device=DEVICE
        ),
        "frame_lengths": torch.tensor(
            [num_frames], dtype=torch.long, device=DEVICE
        ),
        "source_fps": torch.tensor(
            [float(fps)], dtype=torch.float32, device=DEVICE
        ),
    }
    frame_lengths = torch.full(
        (num_tracks,), num_frames, dtype=torch.long, device=DEVICE
    )
    source_fps = torch.full(
        (num_tracks,), float(fps), dtype=torch.float32, device=DEVICE
    )
    key_padding_mask = torch.ones(
        (num_tracks, num_frames), dtype=torch.bool, device=DEVICE
    )

    av_logits, audio_logits, visual_logits = model(
        waveform=waveform,
        visual=visual,
        audio_lengths=scene["audio_lengths"],
        frame_lengths=frame_lengths,
        key_padding_mask=key_padding_mask,
        source_fps=source_fps,
        scene=scene,
    )

    probabilities = torch.sigmoid(av_logits)
    return {
        track_id: probabilities[index].float().cpu().numpy().reshape(-1)
        for index, track_id in enumerate(track_ids)
    }


# ============================================================
# SPEAKER STATE
# ============================================================

class SpeakerState:
    def __init__(self):
        self.smoothed_score = None
        self.active = False
        self.last_active_time = 0.0
        self.last_segment_time = 0.0

    def update(self, raw_score, now):
        if self.smoothed_score is None:
            self.smoothed_score = raw_score
        else:
            self.smoothed_score = (
                CONFIDENCE_ALPHA * raw_score
                + (1.0 - CONFIDENCE_ALPHA) * self.smoothed_score
            )

        score = float(self.smoothed_score)
        if score >= SPEAKING_THRESHOLD:
            self.active = True
            self.last_active_time = now
        elif (
            self.active
            and now - self.last_active_time >= SPEAKER_RELEASE_SECONDS
        ):
            self.active = False

        return score, self.active


# ============================================================
# EXPORT
# ============================================================

def export_session(audio, speaker_audio, events, metadata):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    session_name = datetime.now().strftime("CAST_ASD_%Y%m%d_%H%M%S")
    session_dir = OUTPUT_DIR / session_name
    session_dir.mkdir(parents=True, exist_ok=True)

    sf.write(session_dir / "full_microphone.wav", audio, SAMPLE_RATE)

    speaker_dir = session_dir / "speakers"
    speaker_dir.mkdir(exist_ok=True)
    speaker_files = {}

    for face_id, waveform in speaker_audio.items():
        if waveform is None or len(waveform) == 0:
            continue
        filename = f"Speaker_{face_id}.wav"
        sf.write(speaker_dir / filename, waveform, SAMPLE_RATE)
        speaker_files[str(face_id)] = f"speakers/{filename}"

    metadata["speaker_audio_files"] = speaker_files
    metadata["events"] = events

    with open(
        session_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nExport completed:")
    print(session_dir)
    print("Speaker files:", len(speaker_files))


def diagnose_overlapping_extractions(mixture, speaker_audio, events):
    """Flag candidate WAVs that remain near-duplicates of each other and the mix."""
    face_ids = sorted(speaker_audio)
    by_face = defaultdict(list)
    for event in events:
        by_face[int(event["face_id"])].append(
            (float(event["start_seconds"]), float(event["end_seconds"]))
        )

    def corr(a, b):
        if len(a) < 16 or len(a) != len(b):
            return None
        if float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
            return None
        value = float(np.corrcoef(a, b)[0, 1])
        return value if np.isfinite(value) else None

    results = []
    for i, face_a in enumerate(face_ids):
        for face_b in face_ids[i + 1:]:
            overlaps = []
            for a0, a1 in by_face.get(int(face_a), []):
                for b0, b1 in by_face.get(int(face_b), []):
                    lo, hi = max(a0, b0, 0.0), min(a1, b1, len(mixture) / SAMPLE_RATE)
                    if hi > lo:
                        overlaps.append((lo, hi))
            if not overlaps:
                continue

            overlaps.sort()
            merged = []
            for lo, hi in overlaps:
                if merged and lo <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                else:
                    merged.append((lo, hi))

            aa, bb, mm = [], [], []
            duration = 0.0
            for lo, hi in merged:
                s = max(0, int(round(lo * SAMPLE_RATE)))
                e = min(len(mixture), int(round(hi * SAMPLE_RATE)))
                if e <= s:
                    continue
                aa.append(np.asarray(speaker_audio[face_a][s:e], dtype=np.float32))
                bb.append(np.asarray(speaker_audio[face_b][s:e], dtype=np.float32))
                mm.append(np.asarray(mixture[s:e], dtype=np.float32))
                duration += (e - s) / SAMPLE_RATE
            if not aa:
                continue

            a, b, mix = np.concatenate(aa), np.concatenate(bb), np.concatenate(mm)
            cab, cam, cbm = corr(a, b), corr(a, mix), corr(b, mix)
            duplicate = (
                cab is not None and cam is not None and cbm is not None
                and cab >= 0.98 and cam >= 0.98 and cbm >= 0.98
            )
            results.append({
                "face_id_a": int(face_a),
                "face_id_b": int(face_b),
                "overlap_seconds": round(duration, 3),
                "output_to_output_correlation": cab,
                "face_a_output_to_mixture_correlation": cam,
                "face_b_output_to_mixture_correlation": cbm,
                "status": (
                    "near_duplicate_of_mixture_during_overlap"
                    if duplicate else "independent_separation_not_proven"
                ),
            })
    return results


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 52)
    print("          CAST-ASD LIVE APPLICATION")
    print("=" * 52)

    try:
        duration_minutes = float(
            input("\nEnter session duration in minutes (e.g. 5): ")
        )
        if duration_minutes <= 0:
            raise ValueError
    except ValueError:
        print("Invalid duration. Using 5 minutes.")
        duration_minutes = 5.0

    session_duration = duration_minutes * 60.0
    model = load_cast_asd()

    print("\nOpening YuNet face detector...")
    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL), "", (320, 240), 0.65, 0.3, 500
    )

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check CAMERA_INDEX and Windows camera permissions."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = camera.get(cv2.CAP_PROP_FPS)
    print(f"Camera resolution: {actual_width}x{actual_height}")
    print(f"Camera reported FPS: {actual_fps:.2f}")

    tracker = FaceTracker()
    recorder = AudioRecorder()
    recorder.start()
    # Anchor camera timestamps to the first captured microphone sample.
    session_start = recorder.wait_for_audio_clock()
    history_length = WINDOW_SECONDS * CAMERA_FPS * 4

    # CAST-ASD receives full-face crops with presence flags.
    frame_history = defaultdict(
        lambda: deque(maxlen=history_length)
    )

    speaker_states = defaultdict(SpeakerState)

    # Store ClearerVoice-compatible padded full-face color crops per track.
    # Only observed frames are stored; the separator resamples them to 25 fps.
    visual_recordings = defaultdict(list)

    speaker_chunks = defaultdict(list)  # retained for compatibility/debug
    events = []
    last_scores, last_raw_scores = {}, {}
    last_inference = 0.0
    total_face_ids = set()
    track_frame_stats = defaultdict(lambda: {
        "observed_frames": 0,
        "first_seen_seconds": None,
        "last_seen_seconds": None,
        "max_observation_gap_seconds": 0.0,
    })
    last_observed_time = {}

    print("\nLive detection started.")
    print("Press Q to stop early.")
    print("Green = active speaker | Amber = detected face")

    try:
        while True:
            ok, original_frame = camera.read()
            if not ok:
                print("Camera frame unavailable.")
                break

            now = time.monotonic()
            timestamp = max(0.0, now - session_start)
            if timestamp >= session_duration:
                print("\nSelected session duration completed.")
                break

            frame = enhance_low_light(original_frame)
            height, width = frame.shape[:2]

            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)

            detections = []

            if faces is not None:
                for face in faces:
                    x, y, w, h = face[:4]
                    if float(face[-1]) >= 0.65:
                        detections.append(
                            (int(x), int(y), int(w), int(h))
                        )

            assignments = tracker.update(detections, timestamp)
            current_faces = {}

            for det_index, bbox in enumerate(detections):
                face_id = assignments[det_index]
                current_faces[face_id] = bbox
                total_face_ids.add(face_id)

            # Preserve the full-face crop required by ClearerVoice-Studio.
            # The timestamp is already relative to session_start (audio time 0).
            for face_id in list(tracker.tracks.keys()):
                if face_id in current_faces:
                    full_face_crop = crop_face(
                        frame, current_faces[face_id]
                    )
                    tse_face_crop = crop_tse_face(
                        frame, current_faces[face_id]
                    )
                    # Store grayscale frames to reduce per-session memory.
                    tse_face_crop = cv2.cvtColor(
                        tse_face_crop, cv2.COLOR_BGR2GRAY
                    )
                    visual_recordings[face_id].append(
                        (timestamp, tse_face_crop)
                    )
                    stats = track_frame_stats[face_id]
                    if stats["first_seen_seconds"] is None:
                        stats["first_seen_seconds"] = round(timestamp, 4)
                    previous_seen = last_observed_time.get(face_id)
                    if previous_seen is not None:
                        stats["max_observation_gap_seconds"] = round(
                            max(
                                stats["max_observation_gap_seconds"],
                                timestamp - previous_seen,
                            ),
                            4,
                        )
                    stats["last_seen_seconds"] = round(timestamp, 4)
                    stats["observed_frames"] += 1
                    last_observed_time[face_id] = timestamp
                    frame_history[face_id].append(
                        (timestamp, full_face_crop, 1)
                    )
                else:
                    # CAST-ASD history keeps a missing-frame marker. Do not add
                    # a fake visual reference frame to the TSE input sequence.
                    frame_history[face_id].append(
                        (
                            timestamp,
                            np.full((FACE_SIZE, FACE_SIZE), 128, dtype=np.uint8),
                            0,
                        )
                    )

            # CAST-ASD sliding-window inference.
            if now - last_inference >= INFERENCE_INTERVAL:
                last_inference = now
                audio, audio_end_time = recorder.latest_with_end_time(
                    WINDOW_SECONDS
                )
                expected_samples = WINDOW_SECONDS * SAMPLE_RATE

                if len(audio) >= expected_samples and audio_end_time is not None:
                    audio = audio[-expected_samples:]
                    usable_tracks = {}
                    window_end = float(audio_end_time)
                    window_start = max(
                        0.0, window_end - len(audio) / SAMPLE_RATE
                    )

                    for face_id, history in frame_history.items():
                        if face_id not in tracker.tracks:
                            continue
                        sampled_frames, presence_ratio = (
                            sample_timestamped_history(
                                list(history),
                                window_start,
                                window_end,
                                CAMERA_FPS,
                            )
                        )

                        expected_frames = (
                            WINDOW_SECONDS * CAMERA_FPS
                        )
                        if (
                            sampled_frames is None
                            or len(sampled_frames) != expected_frames
                        ):
                            continue
                        if presence_ratio < MIN_FACE_PRESENCE:
                            continue

                        usable_tracks[face_id] = sampled_frames

                    if usable_tracks:
                        try:
                            scores = infer_speakers(
                                model,
                                audio,
                                usable_tracks,
                                CAMERA_FPS,
                            )

                            for face_id, frame_scores in scores.items():
                                if len(frame_scores) == 0:
                                    continue

                                recent = frame_scores[
                                    -min(12, len(frame_scores)):
                                ]
                                raw_score = float(np.mean(recent))
                                last_raw_scores[face_id] = raw_score

                                smoothed, active = speaker_states[
                                    face_id
                                ].update(raw_score, now)
                                last_scores[face_id] = smoothed
                                state = speaker_states[face_id]

                                if (
                                    active
                                    and raw_score >= SPEAKING_THRESHOLD
                                    and now - state.last_segment_time
                                    >= INFERENCE_INTERVAL * 0.8
                                ):
                                    # Diagnostic only: this is mixed mic audio,
                                    # never exported as an isolated speaker file.
                                    segment = audio[-SAMPLE_RATE:].copy()
                                    speaker_chunks[face_id].append(segment)
                                    state.last_segment_time = now

                                    events.append({
                                        "face_id": int(face_id),
                                        "start_seconds": round(
                                            max(0.0, window_end - 0.48), 3
                                        ),
                                        "end_seconds": round(window_end, 3),
                                        "score_window_seconds": 0.48,
                                        "raw_score": round(raw_score, 5),
                                        "smoothed_score": round(smoothed, 5),
                                    })

                            for face_id in list(last_scores):
                                if face_id not in tracker.tracks:
                                    last_scores.pop(face_id, None)
                                    last_raw_scores.pop(face_id, None)

                        except Exception:
                            print("\nCAST-ASD inference error:")
                            traceback.print_exc()

            # Draw overlays.
            for det_index, bbox in enumerate(detections):
                face_id = assignments[det_index]
                x, y, w, h = bbox
                score = last_scores.get(face_id, 0.0)
                raw = last_raw_scores.get(face_id, 0.0)
                active = speaker_states[face_id].active

                color = (
                    (0, 255, 0)
                    if active
                    else (0, 180, 255)
                )
                label = (
                    f"Speaker {face_id}"
                    if active
                    else f"Face {face_id}"
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2,
                )
                cv2.putText(
                    frame,
                    f"{label} ASD:{score:.2f}",
                    (x, max(22, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                cv2.putText(
                    frame,
                    f"{w}x{h}px Raw:{raw:.2f}",
                    (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )

            remaining = max(
                0, session_duration - timestamp
            )
            cv2.putText(
                frame,
                f"CAST-ASD | {DEVICE} | Threshold:{SPEAKING_THRESHOLD:.2f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Remaining:{remaining:.0f}s | Faces:{len(detections)} | Q=Stop",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Camera:{width}x{height} | Target TSE FPS:{CAMERA_FPS}",
                (15, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow(
                "CAST-ASD Live Active Speaker Detection",
                frame,
            )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        print("\nStopping camera and microphone...")
        camera.release()
        recorder.stop()
        cv2.destroyAllWindows()

        full_audio = recorder.full_recording()

        metadata = {
            "application": "CAST-ASD Live",
            "model": "CAST-ASD MSDWild pretrained checkpoint",
            "checkpoint": str(CHECKPOINT),
            "config": str(CONFIG),
            "device": DEVICE,
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "sample_rate": SAMPLE_RATE,
            "camera_resolution": [actual_width, actual_height],
            "camera_fps_setting": CAMERA_FPS,
            "camera_reported_fps": float(actual_fps),
            "session_duration_minutes": duration_minutes,
            "speaking_threshold": SPEAKING_THRESHOLD,
            "release_threshold": RELEASE_THRESHOLD,
            "confidence_alpha": CONFIDENCE_ALPHA,
            "speaker_release_seconds": SPEAKER_RELEASE_SECONDS,
            "tracker_settings": {
                "max_missing_seconds": TRACK_MAX_MISSING_SECONDS,
                "iou_threshold": TRACK_IOU_THRESHOLD,
                "center_distance_gate": TRACK_CENTER_DISTANCE,
                "max_size_ratio": TRACK_MAX_SIZE_RATIO,
                "max_match_cost": TRACK_MAX_MATCH_COST,
            },
            "face_ids_detected": sorted(
                int(x) for x in total_face_ids
            ),
            "voice_extraction_model": "AV_MossFormer2_TSE_16K",
            "voice_extraction_device": None,
            "voice_extraction_status": "not_started",
            "speaker_files_are_isolated": False,
            "audio_video_sync": (
                "camera and CAST-ASD event timestamps are relative to the "
                "first captured microphone sample; each sliding audio window "
                "uses the audio callback end timestamp"
            ),
            "audio_timeline_origin": "first microphone callback time minus first block duration",
            "face_track_diagnostics": {
                str(face_id): dict(values)
                for face_id, values in track_frame_stats.items()
            },
            "unique_face_track_count": len(total_face_ids),
            "visual_reference": (
                "YuNet padded full-face crop converted to grayscale 224x224; "
                "separator applies its configured 112x112 center crop"
            ),
            "limitations": [
                "AV-MossFormer2 is a single-target extraction model. "
                "Each face is processed separately against the same microphone mixture.",
                "Simultaneous speakers may have cross-talk; clean multi-speaker "
                "separation is not guaranteed.",
                "CAST-ASD activity scores select candidate extraction windows; "
                "they do not prove that a voice was isolated.",
                "A single microphone cannot physically reject off-camera voices. "
                "AV-TSE may suppress them only when the visual reference is clear.",
                "The tracker is geometric; abrupt movement, occlusion, or "
                "detector failures can still split or swap identities.",
                "Output signal checks are screening metrics, not proof of "
                "intelligibility or speaker purity."
            ],
        }

        extracted_speakers = {}
        extraction_report = {}

        try:
            if (
                len(full_audio) > 0
                and visual_recordings
                and events
            ):
                separator = AVMossFormer2Separator()
                metadata["voice_extraction_device"] = str(
                    separator.device
                )

                for face_id, timestamped_frames in visual_recordings.items():
                    face_events = [
                        event
                        for event in events
                        if int(event["face_id"]) == int(face_id)
                    ]
                    if not face_events:
                        continue

                    frame_times = np.asarray(
                        [item[0] for item in timestamped_frames],
                        dtype=np.float64,
                    )
                    frame_images = [
                        item[1] for item in timestamped_frames
                    ]

                    extracted, metrics = separator.extract(
                        full_audio,
                        frame_times,
                        frame_images,
                        face_events,
                        face_id,
                        audio_start_time=session_start,
                    )

                    extraction_report[str(face_id)] = metrics
                    if metrics.get("accepted", False):
                        extracted_speakers[face_id] = extracted

                metadata["voice_extraction_status"] = (
                    "completed_with_signal_screened_outputs"
                    if extracted_speakers
                    else "completed_no_output_passed_signal_screen"
                )

            elif len(full_audio) == 0:
                metadata["voice_extraction_status"] = "skipped_no_audio"
            elif not visual_recordings:
                metadata["voice_extraction_status"] = "skipped_no_face_video"
            else:
                metadata["voice_extraction_status"] = (
                    "skipped_no_speaker_events"
                )

        except Exception as exc:
            metadata["voice_extraction_status"] = "failed"
            metadata["voice_extraction_error"] = repr(exc)
            print("\nAV-MossFormer2 extraction failed:")
            traceback.print_exc()

        metadata["voice_extraction_report"] = extraction_report
        metadata["overlap_separation_diagnostics"] = (
            diagnose_overlapping_extractions(full_audio, extracted_speakers, events)
            if extracted_speakers else []
        )

        if not extracted_speakers:
            metadata["speaker_files_are_isolated"] = False
            metadata["fallback_note"] = (
                "No extracted speaker waveform passed the signal screening "
                "checks. Only full_microphone.wav is exported; mixed "
                "microphone snippets are deliberately not labelled as "
                "isolated speaker files."
            )
            export_session(
                full_audio,
                {},
                events,
                metadata,
            )
        else:
            metadata["speaker_files_are_isolated"] = False
            metadata["speaker_files_status"] = (
                "AV-MossFormer2 extraction candidates; speaker purity is not "
                "verified. Check overlap_separation_diagnostics."
            )
            export_session(
                full_audio,
                extracted_speakers,
                events,
                metadata,
            )

if __name__ == "__main__":
    main()
