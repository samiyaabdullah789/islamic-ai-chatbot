"""Quick IndicTrans2 check on the server (no chatbot needed).

    python -m scripts.indictrans_test

Downloads the two models on first run (about 2 GB), then translates a
few answers to Urdu and back, and writes the result to
evals/results/indictrans_test.txt (the terminal may not show Urdu).
"""

import time
from pathlib import Path

from app.core.config import settings
from app.translation import indictrans

SAMPLES = [
    "A Muslim should wish for his brother what he wishes for himself.",
    "According to the Prophet, the truly strong is the one who controls himself while in anger.",
    "The five pillars of Islam are testifying that there is no God but Allah and that Muhammad is His Messenger, establishing prayer, giving Zakat, performing pilgrimage to the Ka'ba, and fasting in Ramadan.",
    "According to the Hanafi school, eating or drinking forgetfully does not break the fast.",
    "Witr is wajib in the Hanafi school, and sunna according to Abu Yusuf and Muhammad.",
]

out = Path(__file__).resolve().parents[1] / "evals" / "results" / "indictrans_test.txt"
out.parent.mkdir(parents=True, exist_ok=True)
lines = [f"device: {settings.INDICTRANS_DEVICE}"]
for text in SAMPLES:
    start = time.perf_counter()
    urdu = indictrans.to_urdu(text)
    back = indictrans.to_english(urdu)
    seconds = time.perf_counter() - start
    lines += [f"EN:   {text}", f"UR:   {urdu}", f"BACK: {back}", f"time: {seconds:.1f}s", ""]
    print(f"done ({seconds:.1f}s): {text[:50]}", flush=True)
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Saved: {out}")
