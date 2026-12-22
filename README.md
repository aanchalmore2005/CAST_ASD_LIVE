# CAST-ASD Live — Windows / VS Code

This project is a Windows-oriented modular port of the uploaded Kaggle notebook. It retains the notebook's CAST-ASD model API:

```python
from cast_asd.config import load_config
from cast_asd.tasks.scene_asd_task import SceneASDTask
config = load_config("configs/msdwild/cast.yaml", "asd")
model = SceneASDTask.load_from_checkpoint(
    str(CHECKPOINT), cfg=config, map_location="cpu", strict=True
).to("cuda:0").eval()
```

The inference worker also carries over the scene-grouping dictionary added in notebook cell 26. YuNet replaces the notebook's earlier Haar cascade as in cells 74/76. Face crops are grayscale 112x112, the rolling face sequence is 50 frames at 25 FPS, and microphone audio is converted to mono float32 16 kHz.

## Important asset boundary

The uploaded notebook references Kaggle files that were not embedded in the notebook:
- CAST-ASD source repository `https://github.com/prathamg007/CAST-ASD.git`
- `weights/msdwild_cast.ckpt`
- `configs/msdwild/cast.yaml` and the rest of the repository
- YuNet ONNX model `face_detection_yunet_2023mar.onnx`

The ZIP does **not** contain a fabricated checkpoint or cloned model source. You must obtain the repository and checkpoint through their legitimate source and place them as described below. Model loading is real and will fail clearly if assets are missing.

## Windows PowerShell setup

Open PowerShell in the extracted `CAST-ASD-Live` folder.

1. Create and activate an environment (Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If script activation is blocked for this terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

2. Verify the existing CUDA PyTorch installation before installing anything:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

If this prints `2.5.1+cu121` and CUDA is `True`, keep it. The requirements file intentionally does not list torch, torchvision, torchaudio, NumPy, or OpenCV, so pip will not silently replace them. If creating a new venv, install your known-good PyTorch CUDA packages into it using the official PyTorch selector before proceeding.

3. Install supporting packages:

```powershell
python -m pip install -r requirements.txt
```

4. Clone CAST-ASD into `models`:

```powershell
git clone https://github.com/prathamg007/CAST-ASD.git .\models\CAST-ASD
```

5. Place the actual checkpoint at:

```text
CAST-ASD-Live/
  models/
    CAST-ASD/
      configs/msdwild/cast.yaml
      weights/msdwild_cast.ckpt
```

Do not rename another checkpoint to this filename. The checkpoint must match the repository/configuration used by the notebook.

6. Download the YuNet model from the OpenCV Zoo release used by the notebook:

```powershell
Invoke-WebRequest `
  -Uri "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" `
  -OutFile ".\models\face_detection_yunet_2023mar.onnx"
```

7. Start the app:

```powershell
python app.py
```

Open `http://127.0.0.1:7860` in Chrome or Edge. Browser camera/microphone permission is required. Localhost is treated as a secure context by modern browsers.

## VS Code

- Open the extracted folder.
- Select `.venv` with **Python: Select Interpreter**.
- Open `app.py` and run it in the integrated terminal using `python app.py`.
- Keep the terminal open while using the app.

## Outputs

Each session creates a folder under `outputs/<session_id>/` containing whichever speaker WAVs were assigned and `session_report.json`. A ZIP archive is written to `outputs/CAST_ASD_session_<session_id>.zip`.

WAVs are named `Speaker 1.wav`, `Speaker 2.wav`, and `Speaker 3.wav`. A speaker WAV is only written when the model assigned audio to that speaker; empty placeholder WAVs are not generated.

## Model and assignment limitations

- CAST-ASD estimates whether each visible face is speaking. It does not separate mixed microphone audio into isolated voice waveforms.
- This port conservatively selects one winning face per inference window using the model threshold and a score margin. Therefore it can reject uncertain windows, but cannot reliably attribute simultaneous overlapping speakers as independent clean audio streams.
- A microphone segment assigned to a face still contains the microphone mix for that time window. Overlapping speech can remain in each assigned segment.
- Up to three face tracks are considered. Stable IDs use centroid association and may change after long occlusions or crossing paths.
- Off-camera speech has no visible face to match and is not exported as a speaker assignment.
- The notebook's original implementation used a 2-second rolling audio window and 50 face frames. Performance and temporal alignment depend on webcam FPS, browser audio buffering, and GPU throughput.

## Troubleshooting

**`CUDA unavailable`** — confirm the venv uses the CUDA-enabled PyTorch build and that the NVIDIA driver supports it. The worker intentionally does not silently fall back to CPU.

**`CAST-ASD assets are missing`** — verify the repository folder, config YAML, and exact checkpoint path above.

**Checkpoint load errors** — checkpoint and repository revisions must match the notebook's trained artifact. Do not change `strict=True` to hide incompatibility.

**`No module named cast_asd`** — confirm `models/CAST-ASD` exists and contains the `cast_asd` package. The worker starts with that repository as its working directory.

**YuNet model missing** — verify the ONNX file exists at `models/face_detection_yunet_2023mar.onnx`.

**Camera/microphone unavailable** — allow browser permissions, close other applications using the devices, and use `http://127.0.0.1:7860` rather than a LAN IP for local testing.

**Port 7860 or 8765 is busy** — stop the old Python process or change `WORKER_PORT` in `config.py` and the corresponding app port.

**Worker startup diagnostics** — inspect `logs/cast_asd_worker.log` and `logs/application.log`.

**Browser refresh / device release** — close the streaming component before refreshing; stop the app with Ctrl+C in its terminal. The process is registered for shutdown cleanup. If the browser tab is forcibly killed, the OS/browser normally releases devices when the page session ends; check Task Manager if a stale Python process remains.

## Dependency compatibility note

The notebook created a dedicated Python 3.11 environment in Kaggle. Python 3.12 and PyTorch 2.5.1+cu121 compatibility with every dependency in the original CAST-ASD repository was not demonstrated by the notebook. This package preserves your requested Python 3.12 target and existing torch installation, but the exact repository requirements may expose version conflicts. Do not force upgrades/downgrades blindly; use the worker log and repository dependency metadata to resolve any specific import error.



CAST-ASD-Live + AV-MossFormer2 target-speaker extraction

FILES
- app.py: updated full application. Copy into the CAST-ASD-Live project root.
- target_separator.py: AV-MossFormer2 backend. Keep beside app.py.
- app_original.py: unchanged source backup used to prepare the update.

INSTALL / RUN
1. Back up your current project app.py.
2. Copy the updated app.py and target_separator.py into:
   C:\Hpy preojects\CAST-ASD-Live\
   (same folder as the existing app.py; keep the literal folder spelling.)
3. Keep the existing models folder and .venv unchanged.
4. Run from the project folder using its existing environment:
   python app.py
5. Record a session, then press Q or wait for the duration to end.
6. Post-session extraction runs. Exports are written under exports\CAST_ASD_<timestamp>\.

REQUIREMENTS
- Existing CAST-ASD, YuNet, microphone, and camera files must remain in their
  current locations.
- ClearVoice 0.1.2 and the AV_MossFormer2_TSE_16K pretrained checkpoint must
  be available. If the checkpoint download previously timed out, model loading
  may fail until the checkpoint is fully present.
- No dependency reinstall is included or recommended.

BEHAVIOUR
- CAST-ASD live inference is kept in the capture loop.
- AV-MossFormer2 runs after recording, once per tracked face, against the same
  mixed microphone recording. This allows overlapping face targets to be
  extracted independently and also processes sequential speech.
- CAST-ASD activity events gate the 3-second extraction windows.
- If extraction fails, the app still exports the previous CAST-ASD-selected
  mixed snippets as a diagnostic fallback and marks them as NOT isolated in
  metadata.json.

IMPORTANT
This is an integration candidate, not a claim of verified real-world source
separation. Python syntax compilation was checked, but this environment cannot
run the user's webcam, microphone, CUDA installation, or local ClearVoice
checkpoint. Validate output quality with real recordings. The model may leave
bleed-through, especially during overlapping speech; off-camera rejection is
not guaranteed.
