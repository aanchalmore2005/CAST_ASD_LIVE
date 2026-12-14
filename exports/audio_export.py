import zipfile
import soundfile as sf
from config import OUTPUT_DIR, SAMPLE_RATE

class AudioExporter:
    @staticmethod
    def export(session_id, speaker_audio, report):
        folder = OUTPUT_DIR / session_id
        folder.mkdir(parents=True, exist_ok=True)
        wav_names = []
        for number in (1,2,3):
            samples = speaker_audio.get(number)
            if samples is not None and len(samples):
                name = f"Speaker {number}.wav"
                sf.write(folder / name, samples, SAMPLE_RATE, subtype="PCM_16")
                wav_names.append(name)
        from exports.report import ReportBuilder
        ReportBuilder.write(folder / "session_report.json", report)
        archive = OUTPUT_DIR / f"CAST_ASD_session_{session_id}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in wav_names:
                zf.write(folder / name, arcname=name)
            zf.write(folder / "session_report.json", arcname="session_report.json")
        return archive
