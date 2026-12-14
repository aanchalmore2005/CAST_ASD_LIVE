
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

# Request a higher webcam resolution if supported.
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

WINDOW_SECONDS = 3
INFERENCE_INTERVAL = 1.0

# ASD confidence settings.
SPEAKING_THRESHOLD = 0.25
RELEASE_THRESHOLD = 0.25

# EMA smoothing: larger values react faster.
CONFIDENCE_ALPHA = 0.45

# Keep the green box briefly when confidence dips.
SPEAKER_RELEASE_SECONDS = 1.5

MIN_FACE_PRESENCE = 0.25

# Face tracking.
TRACK_MAX_MISSING = 30
TRACK_IOU_THRESHOLD = 0.10
TRACK_CENTER_DISTANCE = 0.65

# Low-light enhancement.
ENABLE_LOW_LIGHT_ENHANCEMENT = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# ============================================================
# VALIDATE PATHS AND IMPORT CAST-ASD
# ============================================================

for path in (REPO, CHECKPOINT, CONFIG, YUNET_MODEL):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

os.chdir(REPO)
sys.path.insert(0, str(REPO))

from cast_asd.config import load_config
from cast_asd.tasks.scene_asd_task import SceneASDTask
from cast_asd.data.media import normalize_waveform


# ============================================================
# LOAD PRETRAINED CAST-ASD
# ============================================================

def load_cast_asd():

    print("\nLoading CAST-ASD configuration...")

    cfg = load_config(str(CONFIG), "asd")

    # Live inference does not use dataset RTTM files.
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
        raise RuntimeError(
            "SceneASDTask does not expose task.model. "
            "Check the task implementation."
        )

    model = model.to(DEVICE).eval()

    print("\nCAST-ASD loaded successfully.")
    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print(
        "Model parameters:",
        sum(p.numel() for p in model.parameters()),
    )

    print("Speaking threshold:", SPEAKING_THRESHOLD)
    print("Release threshold:", RELEASE_THRESHOLD)

    return model


# ============================================================
# LOW-LIGHT IMAGE ENHANCEMENT
# ============================================================

def enhance_low_light(frame):

    if not ENABLE_LOW_LIGHT_ENHANCEMENT:
        return frame

    # CLAHE enhances local contrast without changing image dimensions.
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    lightness, channel_a, channel_b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_SIZE,
    )

    enhanced_lightness = clahe.apply(lightness)

    enhanced_lab = cv2.merge(
        (enhanced_lightness, channel_a, channel_b)
    )

    enhanced = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR,
    )

    return enhanced


# ============================================================
# FACE PREPROCESSING
# ============================================================

def crop_face(frame, bbox):

    blank = np.full(
        (FACE_SIZE, FACE_SIZE),
        128,
        dtype=np.uint8,
    )

    x, y, w, h = bbox

    x1 = int(x)
    y1 = int(y)
    x2 = int(x + w)
    y2 = int(y + h)

    if x1 >= x2 or y1 >= y2:
        return blank

    height, width = frame.shape[:2]

    # Preserve square face crop geometry.
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    size = max(x2 - x1, y2 - y1)

    half = size // 2

    x1s = cx - half
    y1s = cy - half
    x2s = x1s + size
    y2s = y1s + size

    x1c = max(0, x1s)
    y1c = max(0, y1s)
    x2c = min(width, x2s)
    y2c = min(height, y2s)

    if x1c >= x2c or y1c >= y2c:
        return blank

    face = cv2.cvtColor(
        frame[y1c:y2c, x1c:x2c],
        cv2.COLOR_BGR2GRAY,
    )

    pad_top = y1c - y1s
    pad_left = x1c - x1s
    pad_bottom = y2s - y2c
    pad_right = x2s - x2c

    if any(v > 0 for v in (
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    )):
        face = cv2.copyMakeBorder(
            face,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=128,
        )

    face = cv2.resize(
        face,
        (FACE_SIZE, FACE_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )

    return face.astype(np.uint8, copy=False)


# ============================================================
# FACE TRACKER
# ============================================================

def box_iou(a, b):

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    x1 = max(ax, bx)
    y1 = max(ay, by)

    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = aw * ah
    area_b = bw * bh

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def center_distance(a, b):

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    acx = ax + aw / 2
    acy = ay + ah / 2

    bcx = bx + bw / 2
    bcy = by + bh / 2

    distance = np.sqrt(
        (acx - bcx) ** 2 +
        (acy - bcy) ** 2
    )

    scale = max(
        np.sqrt(aw * ah),
        np.sqrt(bw * bh),
        1.0,
    )

    return float(distance / scale)


class FaceTracker:

    def __init__(self, max_missing=TRACK_MAX_MISSING):

        self.next_id = 1
        self.tracks = {}
        self.max_missing = max_missing

    def update(self, detections):

        assignments = {}

        used_tracks = set()
        used_detections = set()

        candidates = []

        for track_id, track in self.tracks.items():

            for det_index, detection in enumerate(detections):

                old_bbox = track["bbox"]

                overlap = box_iou(
                    old_bbox,
                    detection,
                )

                distance = center_distance(
                    old_bbox,
                    detection,
                )

                # IoU helps when boxes overlap.
                # Center distance helps when the face moves.
                if (
                    overlap >= TRACK_IOU_THRESHOLD
                    or distance <= TRACK_CENTER_DISTANCE
                ):

                    score = overlap - (0.15 * distance)

                    candidates.append(
                        (score, track_id, det_index)
                    )

        candidates.sort(reverse=True)

        for score, track_id, det_index in candidates:

            if track_id in used_tracks:
                continue

            if det_index in used_detections:
                continue

            self.tracks[track_id]["bbox"] = detections[det_index]
            self.tracks[track_id]["missing"] = 0

            assignments[det_index] = track_id

            used_tracks.add(track_id)
            used_detections.add(det_index)

        for det_index, detection in enumerate(detections):

            if det_index in used_detections:
                continue

            track_id = self.next_id
            self.next_id += 1

            self.tracks[track_id] = {
                "bbox": detection,
                "missing": 0,
            }

            assignments[det_index] = track_id

            used_tracks.add(track_id)

        for track_id in list(self.tracks):

            if track_id not in used_tracks:
                self.tracks[track_id]["missing"] += 1

            if self.tracks[track_id]["missing"] > self.max_missing:
                del self.tracks[track_id]

        return assignments


# ============================================================
# MICROPHONE RECORDER
# ============================================================

class AudioRecorder:

    def __init__(self):

        self.lock = threading.Lock()

        self.chunks = deque()
        self.all_audio = []

        self.chunk_samples = 0

        self.stream = None

    def callback(self, indata, frames, timing, status):

        if status:
            print("Microphone status:", status)

        chunk = indata[:, 0].copy()

        with self.lock:

            self.chunks.append(chunk)
            self.all_audio.append(chunk)

            self.chunk_samples += len(chunk)

            maximum = int(
                (WINDOW_SECONDS + 2) * SAMPLE_RATE
            )

            while (
                self.chunks
                and self.chunk_samples > maximum
            ):

                removed = self.chunks.popleft()
                self.chunk_samples -= len(removed)

    def start(self):

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self.callback,
            blocksize=1024,
        )

        self.stream.start()

        print("Microphone recording started.")

    def latest(self, seconds):

        required = int(seconds * SAMPLE_RATE)

        with self.lock:

            if not self.chunks:
                return np.zeros(0, dtype=np.float32)

            audio = np.concatenate(list(self.chunks))

        return audio[-required:].copy()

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
# CAST-ASD SCENE INFERENCE
# ============================================================

@torch.inference_mode()
def infer_speakers(model, audio_np, face_tracks, fps):

    if len(audio_np) == 0 or not face_tracks:
        return {}

    track_ids = list(face_tracks.keys())

    # Visual input: [tracks, frames, 112, 112]
    visual_array = np.stack([
        np.stack(face_tracks[track_id])
        for track_id in track_ids
    ])

    visual = torch.from_numpy(
        visual_array.astype(np.uint8, copy=False)
    ).to(DEVICE)

    num_tracks = len(track_ids)
    num_frames = visual.shape[1]

    # One shared audio waveform for this scene.
    waveform = torch.from_numpy(
        audio_np.astype(np.float32, copy=False)
    ).unsqueeze(0)

    waveform, _ = normalize_waveform(waveform)

    # Shape: [1, 1, samples]
    waveform = waveform.unsqueeze(1).to(DEVICE)

    audio_length = waveform.shape[-1]

    # CAST scene grouping.
    scene = {

        "index": torch.zeros(
            num_tracks,
            dtype=torch.long,
            device=DEVICE,
        ),

        "slot": torch.arange(
            num_tracks,
            dtype=torch.long,
            device=DEVICE,
        ),

        "mask": torch.ones(
            (1, num_tracks),
            dtype=torch.bool,
            device=DEVICE,
        ),

        "audio_lengths": torch.tensor(
            [audio_length],
            dtype=torch.long,
            device=DEVICE,
        ),

        "frame_lengths": torch.tensor(
            [num_frames],
            dtype=torch.long,
            device=DEVICE,
        ),

        "source_fps": torch.tensor(
            [float(fps)],
            dtype=torch.float32,
            device=DEVICE,
        ),
    }

    frame_lengths = torch.full(
        (num_tracks,),
        num_frames,
        dtype=torch.long,
        device=DEVICE,
    )

    source_fps = torch.full(
        (num_tracks,),
        float(fps),
        dtype=torch.float32,
        device=DEVICE,
    )

    key_padding_mask = torch.ones(
        (num_tracks, num_frames),
        dtype=torch.bool,
        device=DEVICE,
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

    results = {}

    for index, track_id in enumerate(track_ids):

        results[track_id] = (
            probabilities[index]
            .float()
            .cpu()
            .numpy()
            .reshape(-1)
        )

    return results


# ============================================================
# SPEAKER CONFIDENCE AND HYSTERESIS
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

            alpha = CONFIDENCE_ALPHA

            self.smoothed_score = (
                alpha * raw_score
                + (1.0 - alpha) * self.smoothed_score
            )

        score = float(self.smoothed_score)

        if score >= SPEAKING_THRESHOLD:

            self.active = True
            self.last_active_time = now

        elif (
            self.active
            and score < RELEASE_THRESHOLD
            and now - self.last_active_time >= SPEAKER_RELEASE_SECONDS
        ):

            self.active = False

        elif (
            self.active
            and now - self.last_active_time >= SPEAKER_RELEASE_SECONDS
        ):

            self.active = False

        return score, self.active


# ============================================================
# EXPORT SESSION
# ============================================================

def export_session(
    audio,
    speaker_chunks,
    events,
    metadata,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    session_name = datetime.now().strftime(
        "CAST_ASD_%Y%m%d_%H%M%S"
    )

    session_dir = OUTPUT_DIR / session_name

    session_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    sf.write(
        session_dir / "full_microphone.wav",
        audio,
        SAMPLE_RATE,
    )

    speaker_dir = session_dir / "speakers"

    speaker_dir.mkdir(exist_ok=True)

    speaker_files = {}

    for face_id, chunks in speaker_chunks.items():

        if not chunks:
            continue

        speaker_audio = np.concatenate(chunks)

        filename = f"Speaker_{face_id}.wav"

        sf.write(
            speaker_dir / filename,
            speaker_audio,
            SAMPLE_RATE,
        )

        speaker_files[str(face_id)] = filename

    metadata["speaker_audio_files"] = speaker_files

    metadata["audio_note"] = (
        "Speaker files contain time segments selected using "
        "CAST-ASD active-speaker predictions. They are portions "
        "of the original mixed microphone recording, not isolated "
        "voice tracks. Overlapping speakers and background sounds "
        "may remain in these files."
    )

    with open(
        session_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print("\nExport completed:")
    print(session_dir)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    print("=" * 52)
    print("          CAST-ASD LIVE APPLICATION")
    print("=" * 52)

    # Select session duration.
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

    print(
        f"\nSession duration: {duration_minutes:g} minutes"
    )

    model = load_cast_asd()

    print("\nOpening YuNet face detector...")

    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL),
        "",
        (320, 240),
        0.65,
        0.3,
        500,
    )

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW,
    )

    if not camera.isOpened():

        raise RuntimeError(
            "Could not open webcam. Check CAMERA_INDEX "
            "and Windows camera permissions."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT,
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        CAMERA_FPS,
    )

    actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = camera.get(cv2.CAP_PROP_FPS)

    print(
        f"Camera resolution: {actual_width}x{actual_height}"
    )

    print(
        f"Camera reported FPS: {actual_fps:.2f}"
    )

    tracker = FaceTracker()

    recorder = AudioRecorder()

    recorder.start()

    history_length = WINDOW_SECONDS * CAMERA_FPS

    frame_history = defaultdict(
        lambda: deque(maxlen=history_length)
    )

    presence_history = defaultdict(
        lambda: deque(maxlen=history_length)
    )

    speaker_states = defaultdict(SpeakerState)

    speaker_chunks = defaultdict(list)

    events = []

    last_scores = {}
    last_raw_scores = {}

    last_inference = 0.0

    session_start = time.monotonic()

    # Sample video frames at the configured model FPS.
    next_video_sample = session_start
    sample_interval = 1.0 / CAMERA_FPS

    total_face_ids = set()

    print("\nLive detection started.")
    print("Press Q to stop early.")
    print("Green = active speaker.")
    print("Amber = face detected, not currently active.")
    print("The displayed score is the smoothed ASD confidence.")

    try:

        while True:

            ok, original_frame = camera.read()

            if not ok:

                print("Camera frame unavailable.")
                break

            now = time.monotonic()

            timestamp = now - session_start

            if timestamp >= session_duration:

                print("\nSelected session duration completed.")
                break

            # ------------------------------------------------
            # LOW-LIGHT ENHANCEMENT
            # ------------------------------------------------

            frame = enhance_low_light(original_frame)

            height, width = frame.shape[:2]

            # ------------------------------------------------
            # FACE DETECTION
            # ------------------------------------------------

            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            detections = []

            if faces is not None:

                for face in faces:

                    x, y, w, h = face[:4]

                    confidence = float(face[-1])

                    if confidence < 0.65:
                        continue

                    bbox = (
                        int(x),
                        int(y),
                        int(w),
                        int(h),
                    )

                    detections.append(bbox)

            assignments = tracker.update(detections)

            current_faces = {}

            for det_index, bbox in enumerate(detections):

                face_id = assignments[det_index]

                current_faces[face_id] = bbox

                total_face_ids.add(face_id)

            # ------------------------------------------------
            # SAMPLE VIDEO AT 25 FPS
            # ------------------------------------------------

            if now >= next_video_sample:

                # Do not try to catch up by inserting many copies
                # if the webcam temporarily stalls.
                next_video_sample = now + sample_interval

                active_ids = set(tracker.tracks.keys())

                for face_id in active_ids:

                    if face_id in current_faces:

                        face_crop = crop_face(
                            frame,
                            current_faces[face_id],
                        )

                        presence = 1

                    else:

                        face_crop = np.full(
                            (FACE_SIZE, FACE_SIZE),
                            128,
                            dtype=np.uint8,
                        )

                        presence = 0

                    frame_history[face_id].append(face_crop)

                    presence_history[face_id].append(presence)

            # ------------------------------------------------
            # CAST-ASD INFERENCE
            # ------------------------------------------------

            if now - last_inference >= INFERENCE_INTERVAL:

                last_inference = now

                audio = recorder.latest(WINDOW_SECONDS)

                expected_samples = (
                    WINDOW_SECONDS * SAMPLE_RATE
                )

                if len(audio) >= expected_samples:

                    audio = audio[-expected_samples:]

                    usable_tracks = {}

                    required_frames = (
                        WINDOW_SECONDS * CAMERA_FPS
                    )

                    for face_id, history in frame_history.items():

                        if len(history) != required_frames:
                            continue

                        presence = list(
                            presence_history[face_id]
                        )

                        if not presence:
                            continue

                        if np.mean(presence) < MIN_FACE_PRESENCE:
                            continue

                        usable_tracks[face_id] = list(history)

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

                                # Approximately the most recent second
                                # of model frame-level predictions.
                                recent = frame_scores[
                                    -min(12, len(frame_scores)):
                                ]

                                raw_score = float(
                                    np.mean(recent)
                                )

                                last_raw_scores[face_id] = raw_score

                                smoothed_score, active = (
                                    speaker_states[face_id].update(
                                        raw_score,
                                        now,
                                    )
                                )

                                last_scores[face_id] = smoothed_score

                                state = speaker_states[face_id]

                                # Each inference contributes the latest
                                # one-second audio segment at most once.
                                if (
                                    active
                                    and now - state.last_segment_time
                                    >= INFERENCE_INTERVAL * 0.8
                                ):

                                    segment = audio[
                                        -SAMPLE_RATE:
                                    ].copy()

                                    speaker_chunks[face_id].append(
                                        segment
                                    )

                                    state.last_segment_time = now

                                    events.append({

                                        "face_id": int(face_id),

                                        "start_seconds": round(
                                            max(0.0, timestamp - 1.0),
                                            3,
                                        ),

                                        "end_seconds": round(
                                            timestamp,
                                            3,
                                        ),

                                        "raw_score": round(
                                            raw_score,
                                            5,
                                        ),

                                        "smoothed_score": round(
                                            smoothed_score,
                                            5,
                                        ),
                                    })

                            # Remove stale confidence display values.
                            for face_id in list(last_scores):

                                if face_id not in tracker.tracks:

                                    last_scores.pop(face_id, None)
                                    last_raw_scores.pop(face_id, None)

                        except Exception:

                            print(
                                "\nCAST-ASD inference error:"
                            )

                            traceback.print_exc()

            # ------------------------------------------------
            # DISPLAY FACES AND CONFIDENCE
            # ------------------------------------------------

            for det_index, bbox in enumerate(detections):

                face_id = assignments[det_index]

                x, y, w, h = bbox

                score = last_scores.get(
                    face_id,
                    0.0,
                )

                raw_score = last_raw_scores.get(
                    face_id,
                    0.0,
                )

                state = speaker_states[face_id]

                active = state.active

                if active:

                    color = (0, 255, 0)

                    label = (
                        f"Speaker {face_id} "
                        f"ASD:{score:.2f}"
                    )

                else:

                    color = (0, 180, 255)

                    label = (
                        f"Face {face_id} "
                        f"ASD:{score:.2f}"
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
                    label,
                    (x, max(22, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

                # Show face dimensions to diagnose camera distance.
                cv2.putText(
                    frame,
                    f"{w}x{h}px",
                    (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )

                # Show raw score separately from smoothed score.
                cv2.putText(
                    frame,
                    f"Raw:{raw_score:.2f}",
                    (x, y + h + 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1,
                )

            # ------------------------------------------------
            # STATUS DISPLAY
            # ------------------------------------------------

            remaining = max(
                0,
                session_duration - timestamp,
            )

            cv2.putText(
                frame,
                (
                    f"CAST-ASD | {DEVICE} | "
                    f"Threshold:{SPEAKING_THRESHOLD:.2f}"
                ),
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                (
                    f"Remaining:{remaining:.0f}s | "
                    f"Faces:{len(detections)} | Q=Stop"
                ),
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                (
                    f"Camera:{width}x{height} "
                    f"Target FPS:{CAMERA_FPS}"
                ),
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

            "camera_resolution": [
                actual_width,
                actual_height,
            ],

            "camera_fps_setting": CAMERA_FPS,

            "camera_reported_fps": float(actual_fps),

            "low_light_enhancement": ENABLE_LOW_LIGHT_ENHANCEMENT,

            "session_duration_minutes": duration_minutes,

            "speaking_threshold": SPEAKING_THRESHOLD,

            "release_threshold": RELEASE_THRESHOLD,

            "confidence_alpha": CONFIDENCE_ALPHA,

            "speaker_release_seconds": SPEAKER_RELEASE_SECONDS,

            "events": events,

            "face_ids_detected": sorted(
                int(face_id)
                for face_id in total_face_ids
            ),

            "face_ids_with_speaker_audio": sorted(
                int(face_id)
                for face_id in speaker_chunks.keys()
            ),
        }

        export_session(
            full_audio,
            speaker_chunks,
            events,
            metadata,
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
