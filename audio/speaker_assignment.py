from config import MAX_SPEAKERS, SPEECH_THRESHOLD, SCORE_MARGIN

class SpeakerAssigner:
    """Conservative single-winner assignment per inference window; no source separation."""
    def __init__(self):
        self.track_to_speaker = {}
        self.next_speaker = 1

    def reset(self):
        self.track_to_speaker.clear()
        self.next_speaker = 1

    def choose(self, face_ids, scores, threshold=SPEECH_THRESHOLD):
        ranked = sorted(((int(tid), float(scores.get(tid, 0.0))) for tid in face_ids),
                        key=lambda item: item[1], reverse=True)
        if not ranked or ranked[0][1] < threshold:
            return None, ranked
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < SCORE_MARGIN:
            return None, ranked
        track_id = ranked[0][0]
        if track_id not in self.track_to_speaker and self.next_speaker <= MAX_SPEAKERS:
            self.track_to_speaker[track_id] = self.next_speaker
            self.next_speaker += 1
        return self.track_to_speaker.get(track_id), ranked
