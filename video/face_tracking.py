import collections
import cv2
import numpy as np
from config import FACE_SIZE, TRACK_FRAMES

class FaceTracker:
    """Centroid association adapted from the notebook; IDs persist through short misses."""
    def __init__(self, max_faces=3, max_distance=90, max_missed=75):
        self.max_faces, self.max_distance, self.max_missed = max_faces, max_distance, max_missed
        self.next_id, self.tracks, self.centers, self.missed = 1, {}, {}, {}

    def reset(self):
        self.next_id, self.tracks, self.centers, self.missed = 1, {}, {}, {}

    def update(self, frame, gray, boxes):
        for tid in list(self.tracks):
            self.tracks[tid].append(np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.uint8))
        used, active_boxes = set(), []
        for x, y, w, h in boxes[:self.max_faces]:
            center = (int(x+w/2), int(y+h/2))
            candidates = [(np.linalg.norm(np.asarray(center)-np.asarray(c)), tid)
                          for tid, c in self.centers.items() if tid not in used]
            dist, tid = min(candidates, default=(1e9, None))
            if tid is None or dist > self.max_distance:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = collections.deque(
                    [np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.uint8) for _ in range(TRACK_FRAMES)],
                    maxlen=TRACK_FRAMES)
            used.add(tid)
            self.centers[tid], self.missed[tid] = center, 0
            crop = gray[max(0,y):y+h, max(0,x):x+w]
            if crop.size:
                self.tracks[tid][-1] = cv2.resize(crop, (FACE_SIZE, FACE_SIZE))
            active_boxes.append((x,y,w,h,tid))
        for tid in list(self.centers):
            if tid not in used:
                self.missed[tid] = self.missed.get(tid, 0) + 1
                if self.missed[tid] > self.max_missed:
                    self.centers.pop(tid, None); self.tracks.pop(tid, None); self.missed.pop(tid, None)
        return active_boxes

    def ready_tracks(self):
        return [tid for tid, history in list(self.tracks.items())[:self.max_faces]
                if len(history) == TRACK_FRAMES and tid in self.centers]
