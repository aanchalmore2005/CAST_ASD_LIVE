import logging, atexit
import gradio as gr
from fastrtc import Stream
from core.model import CASTASDWorker
from streaming.live_handler import LiveSession, LiveHandler
from config import OUTPUT_DIR, YUNET_MODEL

log = logging.getLogger(__name__)
worker = CASTASDWorker()
session = None
stream = None

def launch():
    global session, stream
    if not YUNET_MODEL.is_file():
        raise FileNotFoundError(f"YuNet ONNX model missing: {YUNET_MODEL}")
    health = worker.start()
    log.info("Model loaded: %s", health)
    try:
        session = LiveSession()
    except Exception:
        worker.stop()
        raise
    stream = Stream(
        LiveHandler(session),
        modality="audio-video", mode="send-receive",
        time_limit=300, concurrency_limit=1,
        rtc_configuration={"iceServers":[{"urls":["stun:stun.l.google.com:19302"]}]},
        ui_args={"title":"CAST-ASD | Live Active Speaker Detection",
                 "subtitle":"Start a timed session, then allow camera and microphone access."}
    )
    css = """
    body, .gradio-container { background: #f4f7fb !important; color: #101828 !important; }
    .gradio-container { max-width: 1200px !important; }
    button.primary { background: #175cd3 !important; }
    """
    with stream.ui:
        gr.Markdown("## Live session")
        duration = gr.Slider(10, 300, value=60, step=10, label="Recording duration (seconds)")
        with gr.Row():
            start_btn = gr.Button("Start session", variant="primary")
            stop_btn = gr.Button("Stop and export", variant="secondary")
        status = gr.JSON(label="CAST-ASD session status")
        download = gr.File(label="Session ZIP export")
        refresh = gr.Timer(1.0)
        def start_session(seconds):
            session.start(seconds)
            return session.snapshot(), None
        def stop_session():
            path = session.finish()
            return session.snapshot(), str(path) if path else None
        def update():
            snap = session.snapshot()
            return snap, snap["export"] if snap["export"] else None
        start_btn.click(start_session, inputs=duration, outputs=[status,download])
        stop_btn.click(stop_session, outputs=[status,download])
        refresh.tick(update, outputs=[status,download])
        gr.Markdown(
            "**Scoring note:** scores are CAST-ASD face-wise speaking probabilities. "
            "A conservative threshold and winner margin reject ambiguous/off-camera speech. "
            "This is not source separation; overlapping voices are still mixed."
        )
    stream.ui.css = css
    atexit.register(worker.stop)
    stream.ui.launch(server_name="127.0.0.1", server_port=7860, share=False, show_error=True)
