"""CAST-ASD HTTP worker. API/checkpoint loading follows the uploaded notebook."""
import os, sys, json, time, base64, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
REPO = Path.cwd()
from config import CHECKPOINT, CONFIG_PATH, WORKER_HOST, WORKER_PORT
from cast_asd.config import load_config
from cast_asd.tasks.scene_asd_task import SceneASDTask

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Configure a working CUDA PyTorch build before launching.")
device = torch.device("cuda:0")
config = load_config(str(CONFIG_PATH.relative_to(REPO)), "asd")
model = SceneASDTask.load_from_checkpoint(
    str(CHECKPOINT), cfg=config, map_location="cpu", strict=True
).to(device).eval()
torch.cuda.synchronize()
lock = threading.Lock()
print("Loaded CAST-ASD parameters:", sum(p.numel() for p in model.parameters()), flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)

class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self.send_json(404, {"error": "Unknown endpoint"})
        self.send_json(200, {
            "status": "ready", "model": "CAST-ASD", "device": str(device),
            "gpu": torch.cuda.get_device_name(0),
            "parameters": sum(p.numel() for p in model.parameters()),
            "endpoint": "/infer"
        })

    def do_POST(self):
        if self.path != "/infer":
            return self.send_json(404, {"error": "Use POST /infer"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 150 * 1024 * 1024:
                raise ValueError("Invalid request size.")
            req = json.loads(self.rfile.read(length))
            faces, frames, samples = int(req["num_faces"]), int(req["num_frames"]), int(req["num_samples"])
            fps = float(req.get("fps", 25.0))
            if not (1 <= faces <= 3 and 5 <= frames <= 1500 and samples > 0 and fps > 0):
                raise ValueError("Invalid face/frame/audio dimensions.")
            audio_bytes = base64.b64decode(req["audio_f32"], validate=True)
            visual_bytes = base64.b64decode(req["visual_u8"], validate=True)
            if len(audio_bytes) != samples * 4 or len(visual_bytes) != faces * frames * 112 * 112:
                raise ValueError("Input byte lengths do not match dimensions.")
            audio = np.frombuffer(audio_bytes, dtype=np.float32).copy()
            visual = np.frombuffer(visual_bytes, dtype=np.uint8).copy().reshape(faces, frames, 112, 112)
            if not np.isfinite(audio).all():
                raise ValueError("Audio contains non-finite values.")
            audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(device)
            visual_tensor = torch.from_numpy(visual).to(device).float()
            audio_lengths = torch.tensor([samples], dtype=torch.long, device=device)
            frame_lengths = torch.full((faces,), frames, dtype=torch.long, device=device)
            # Notebook cell 26 patched scene=None with this CAST scene grouping.
            scene = {
                "index": torch.zeros((faces,), dtype=torch.long, device=device),
                "slot": torch.arange(faces, dtype=torch.long, device=device),
                "mask": torch.ones((1, faces), dtype=torch.bool, device=device),
                "audio_lengths": torch.tensor([samples], dtype=torch.long, device=device),
                "frame_lengths": torch.tensor([frames], dtype=torch.long, device=device),
                "source_fps": torch.tensor([fps], dtype=torch.float32, device=device),
            }
            start = time.perf_counter()
            with lock, torch.inference_mode():
                outputs = model(
                    audio_tensor, visual_tensor, audio_lengths, frame_lengths,
                    key_padding_mask=None, source_fps=fps, scene=scene
                )
                probabilities = model.probabilities(outputs[0]).float().cpu().numpy()
                torch.cuda.synchronize()
            self.send_json(200, {
                "status": "success", "num_faces": faces, "num_frames": frames,
                "fps": fps, "inference_seconds": round(time.perf_counter()-start, 4),
                "speaking_scores": probabilities.tolist(),
                "face_mean_scores": probabilities.mean(axis=1).tolist(),
                "face_max_scores": probabilities.max(axis=1).tolist(),
                "threshold": float(config["asd"].get("decision_threshold", 0.5)),
            })
        except Exception as exc:
            self.send_json(400, {"status": "error", "error": str(exc)})

    def log_message(self, fmt, *args):
        print("[HTTP]", fmt % args, flush=True)

ThreadingHTTPServer((WORKER_HOST, WORKER_PORT), Handler).serve_forever()
