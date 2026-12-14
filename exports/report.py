import json
from datetime import datetime, timezone

class ReportBuilder:
    @staticmethod
    def build(session_id, requested_duration, actual_duration, scores, assignments, error, mapping):
        return {
            "session_id": session_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "requested_duration_seconds": requested_duration,
            "actual_duration_seconds": round(actual_duration, 2),
            "model": "CAST-ASD",
            "speaker_face_mapping": {str(k):v for k,v in mapping.items()},
            "score_history": scores,
            "assignment_history": assignments,
            "last_error": error or None,
            "limitations": [
                "CAST-ASD active-speaker detection is not audio source separation.",
                "Overlapping voices remain mixed in the microphone recording.",
                "Conservative winner selection assigns at most one face per inference window.",
                "Off-camera speech and uncertain matches are left unassigned."
            ]
        }

    @staticmethod
    def write(path, report):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
