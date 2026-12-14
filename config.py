from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
MODEL_REPO = Path(os.getenv("CAST_ASD_REPO", ROOT / "models" / "CAST-ASD")).resolve()
CHECKPOINT = Path(os.getenv("CAST_ASD_CHECKPOINT", MODEL_REPO / "weights" / "msdwild_cast.ckpt")).resolve()
CONFIG_PATH = Path(os.getenv("CAST_ASD_CONFIG", MODEL_REPO / "configs" / "msdwild" / "cast.yaml")).resolve()
YUNET_MODEL = Path(os.getenv("YUNET_MODEL", ROOT / "models" / "face_detection_yunet_2023mar.onnx"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs")).resolve()
LOG_DIR = ROOT / "logs"
WORKER_HOST = "127.0.0.1"
WORKER_PORT = 8765
WORKER_URL = f"http://{WORKER_HOST}:{WORKER_PORT}"
SAMPLE_RATE = 16000
VIDEO_FPS = 25
FACE_SIZE = 112
TRACK_FRAMES = 50
MAX_SPEAKERS = 3
SPEECH_THRESHOLD = 0.5
SCORE_MARGIN = 0.05
MAX_RECORD_SECONDS = 300

for _directory in (OUTPUT_DIR, LOG_DIR, ROOT / "models"):
    _directory.mkdir(parents=True, exist_ok=True)
