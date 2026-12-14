import logging, threading, time
import numpy as np
import cv2
from fastrtc import AudioVideoStreamHandler
from config import TRACK_FRAMES, VIDEO_FPS, MAX_SPEAKERS
from audio.audio_capture import AudioCaptureBuffer
from video.face_detection import YuNetFaceDetector
from video.face_tracking import FaceTracker
from core.inference import CASTASDInference
from audio.speaker_assignment import SpeakerAssigner
from core.session import SessionClock
from exports.audio_export import AudioExporter
from exports.report import ReportBuilder

log = logging.getLogger(__name__)

class LiveSession:
    def __init__(self):
        self.lock = threading.RLock()
        self.clock = SessionClock()
        self.audio = AudioCaptureBuffer()
        self.detector = YuNetFaceDetector()
        self.tracker = FaceTracker(max_faces=MAX_SPEAKERS)
        self.inference = CASTASDInference()
        self.assigner = SpeakerAssigner()
        self.latest_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.latest_scores = {}
        self.active_track = None
        self.speaker_audio = {}
        self.score_history, self.assignment_history = [], []
        self.last_error = ""
        self.export_path = None
        self._thread = None
        self._stop = threading.Event()

    def start(self, duration):
        with self.lock:
            self.clock.start(duration)
            self.audio.reset(); self.tracker.reset(); self.assigner.reset()
            self.latest_scores, self.active_track, self.speaker_audio = {}, None, {}
            self.score_history, self.assignment_history = [], []
            self.last_error, self.export_path = "", None
            self._stop.clear()
        self._thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._thread.start()

    def receive_audio(self, sample_rate, data):
        with self.lock:
            if self.clock.active:
                self.audio.add_frame(sample_rate, data)

    def receive_video(self, frame):
        frame = np.asarray(frame)
        if frame.ndim != 3:
            return
        # FastRTC frame is normally BGR; tolerate RGB frames from browser adapters.
        bgr = frame.copy()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        boxes = self.detector.detect(bgr)
        with self.lock:
            if not self.clock.active:
                return
            tracked = self.tracker.update(bgr, gray, boxes)
            annotated = bgr.copy()
            for x,y,w,h,tid in tracked:
                score = self.latest_scores.get(tid, 0.0)
                active = tid == self.active_track
                color = (35, 190, 80) if active else (205, 215, 225)
                cv2.rectangle(annotated, (x,y), (x+w,y+h), color, 3 if active else 1)
                label = f"ACTIVE | Face {tid} | {score:.2f}" if active else f"Face {tid} | {score:.2f}"
                cv2.putText(annotated, label, (x, max(22,y-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
            self.latest_frame = annotated

    def _inference_loop(self):
        while not self._stop.wait(1.0):
            with self.lock:
                if not self.clock.active:
                    return
                if self.clock.expired():
                    break
                face_ids = self.tracker.ready_tracks()
                audio_window = self.audio.ring.copy()
                new_audio = self.audio.take_pending()
                visual = (np.asarray([np.stack(list(self.tracker.tracks[t])) for t in face_ids], dtype=np.uint8)
                          if face_ids else None)
            if visual is None or len(audio_window) < 24000 or len(new_audio) < 4000:
                continue
            try:
                result = self.inference.infer(audio_window, visual, VIDEO_FPS)
                means = result.get("face_mean_scores", [])
                scores = {face_ids[i]: float(means[i]) for i in range(min(len(face_ids),len(means)))}
                speaker_id, ranked = self.assigner.choose(face_ids, scores, result.get("threshold", .5))
                with self.lock:
                    self.latest_scores, self.active_track = scores, (ranked[0][0] if speaker_id is not None and ranked else None)
                    event = {"elapsed_seconds": round(self.clock.elapsed(),2),
                             "scores": {str(k):v for k,v in scores.items()},
                             "assigned_speaker": speaker_id}
                    self.score_history.append(event)
                    self.assignment_history.append(event)
                    if speaker_id is not None:
                        self.speaker_audio.setdefault(speaker_id, []).append(new_audio.copy())
            except Exception as exc:
                log.exception("CAST-ASD inference failed")
                with self.lock:
                    self.last_error = str(exc)
        self.finish()

    def finish(self):
        with self.lock:
            if self.clock.finished:
                return self.export_path
            self.clock.finish()
            self._stop.set()
            sid = self.clock.session_id or time.strftime("%Y%m%d_%H%M%S")
            audio = {k: np.concatenate(v) for k,v in self.speaker_audio.items() if v}
            report = ReportBuilder.build(
                sid, self.clock.duration, self.clock.elapsed(),
                self.score_history, self.assignment_history, self.last_error,
                self.assigner.track_to_speaker
            )
        self.export_path = AudioExporter.export(sid, audio, report)
        return self.export_path

    def snapshot(self):
        with self.lock:
            return {
                "active": self.clock.active, "elapsed": round(self.clock.elapsed(),1),
                "duration": self.clock.duration, "scores": self.latest_scores.copy(),
                "active_track": self.active_track, "error": self.last_error,
                "export": str(self.export_path) if self.export_path else None
            }

class LiveHandler(AudioVideoStreamHandler):
    def __init__(self, session):
        super().__init__()
        self.session = session

    def copy(self):
        return LiveHandler(self.session)

    def start_up(self):
        # Session begins explicitly from the dashboard Start button.
        pass

    def receive(self, frame):
        if isinstance(frame, tuple) and len(frame) == 2:
            sample_rate, samples = frame
            self.session.receive_audio(sample_rate, samples)

    def video_receive(self, frame):
        if isinstance(frame, tuple) and len(frame) == 2:
            frame = frame[1]
        self.session.receive_video(frame)

    def emit(self):
        return None

    def video_emit(self):
        with self.session.lock:
            return self.session.latest_frame.copy()
