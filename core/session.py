import threading, time
from datetime import datetime, timezone
from config import MAX_RECORD_SECONDS, OUTPUT_DIR

class SessionClock:
    def __init__(self):
        self.lock = threading.RLock()
        self.duration = 60
        self.started_at = None
        self.active = False
        self.finished = False
        self.session_id = None

    def start(self, duration):
        duration = max(10, min(MAX_RECORD_SECONDS, int(duration)))
        with self.lock:
            self.duration = duration
            self.started_at = time.time()
            self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.active, self.finished = True, False
        return self.session_id

    def elapsed(self):
        return 0.0 if self.started_at is None else time.time() - self.started_at

    def expired(self):
        return self.active and self.elapsed() >= self.duration

    def finish(self):
        with self.lock:
            self.active, self.finished = False, True
