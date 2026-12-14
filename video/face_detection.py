import cv2
from config import YUNET_MODEL

class YuNetFaceDetector:
    def __init__(self, score_threshold=0.6, nms_threshold=0.3):
        if not YUNET_MODEL.is_file():
            raise FileNotFoundError(f"YuNet ONNX model missing: {YUNET_MODEL}")
        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL), "", (320, 320), score_threshold, nms_threshold, 5000
        )

    def detect(self, frame):
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, detections = self.detector.detect(frame)
        if detections is None:
            return []
        return [tuple(map(int, row[:4])) for row in detections]
