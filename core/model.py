"""Owns CAST-ASD worker lifecycle; model construction stays in the worker."""
import logging, os, subprocess, sys, time
from pathlib import Path
import requests
from config import MODEL_REPO, CHECKPOINT, CONFIG_PATH, LOG_DIR, WORKER_URL

log = logging.getLogger(__name__)

class CASTASDWorker:
    def __init__(self):
        self.process = None
        self.log_handle = None

    def validate_assets(self):
        missing = [p for p in (MODEL_REPO, CHECKPOINT, CONFIG_PATH) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "CAST-ASD assets are missing:\n" + "\n".join(map(str, missing)) +
                "\nClone the repository and place msdwild_cast.ckpt in its weights folder. "
                "No model is bundled or substituted."
            )

    def start(self, timeout=600):
        if self.healthy():
            return requests.get(WORKER_URL + "/health", timeout=3).json()
        self.validate_assets()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["MPLBACKEND"] = "Agg"
        worker_file = Path(__file__).resolve().parent.parent / "core" / "worker_server.py"
        self.log_handle = open(LOG_DIR / "cast_asd_worker.log", "a", encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(worker_file)],
            cwd=str(MODEL_REPO), env=env,
            stdout=self.log_handle, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("CAST-ASD worker exited. See logs/cast_asd_worker.log.")
            try:
                response = requests.get(WORKER_URL + "/health", timeout=2)
                if response.ok:
                    info = response.json()
                    log.info("CAST-ASD ready: %s", info)
                    return info
            except requests.RequestException:
                pass
            time.sleep(2)
        self.stop()
        raise TimeoutError("CAST-ASD did not become ready within the startup timeout.")

    def healthy(self):
        try:
            return requests.get(WORKER_URL + "/health", timeout=1).ok
        except requests.RequestException:
            return False

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.process = None
        if self.log_handle:
            self.log_handle.close()
            self.log_handle = None
