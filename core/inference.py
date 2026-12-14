import base64, logging, requests
import numpy as np
from config import WORKER_URL

log = logging.getLogger(__name__)

class CASTASDInference:
    def infer(self, audio_f32, visual_u8, fps=25):
        faces, frames = visual_u8.shape[:2]
        payload = {
            "audio_f32": base64.b64encode(np.ascontiguousarray(audio_f32, dtype=np.float32).tobytes()).decode("ascii"),
            "visual_u8": base64.b64encode(np.ascontiguousarray(visual_u8, dtype=np.uint8).tobytes()).decode("ascii"),
            "num_faces": int(faces), "num_frames": int(frames),
            "num_samples": int(len(audio_f32)), "fps": float(fps),
        }
        response = requests.post(WORKER_URL + "/infer", json=payload, timeout=45)
        response.raise_for_status()
        return response.json()
