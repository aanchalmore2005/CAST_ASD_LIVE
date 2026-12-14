import numpy as np
from audio.preprocessing import to_mono_16k

class AudioCaptureBuffer:
    def __init__(self, sample_rate=16000, ring_seconds=2):
        self.sample_rate = sample_rate
        self.ring = np.zeros(0, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.max_samples = sample_rate * ring_seconds

    def add_frame(self, source_rate, samples):
        audio = to_mono_16k(source_rate, samples)
        if audio.size:
            self.ring = np.concatenate((self.ring, audio))[-self.max_samples:]
            self.pending = np.concatenate((self.pending, audio))
        return len(audio)

    def take_pending(self):
        chunk, self.pending = self.pending, np.zeros(0, dtype=np.float32)
        return chunk

    def reset(self):
        self.ring = np.zeros(0, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
