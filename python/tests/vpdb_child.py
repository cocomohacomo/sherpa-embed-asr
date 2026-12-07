"""Child of test_voiceprint_db two-process test: enroll ids after a start file appears."""
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.voiceprint_db import VoiceprintDb  # noqa: E402

user_dir, enc, go, wav, prefix, ready = sys.argv[1:7]
with VoiceprintDb(options={"user_dir": user_dir, "voiceprint_encrypt": enc}, root=REPO) as db:
    Path(ready).write_text("1")  # opened the store: waiting for the start
    while not Path(go).exists():
        time.sleep(0.005)
    for i in range(4):
        db.enroll_file(f"{prefix}{i}", wav)
        db.rename(f"{prefix}{i}", f"{prefix}-{i}")
