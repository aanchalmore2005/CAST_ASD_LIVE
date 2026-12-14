import numpy as np
from scipy.signal import resample_poly
from math import gcd
from config import SAMPLE_RATE

def to_mono_16k(sample_rate, data):
    arr = np.asarray(data)
    if arr.ndim == 2:
        # FastRTC audio convention may be [samples, channels] or [channels, samples].
        if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        audio = arr.astype(np.float32) / 32768.0
    else:
        audio = arr.astype(np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if int(sample_rate) != SAMPLE_RATE and audio.size:
        divisor = gcd(int(sample_rate), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, int(sample_rate) // divisor).astype(np.float32)
    return np.clip(audio, -1.0, 1.0)
