"""English <-> Urdu with IndicTrans2 (ai4bharat, MIT licence).

A dedicated translation model: it only translates, it does not add
content the way a chat model does. Loaded on first use; the device is
INDICTRANS_DEVICE ("cpu" by default, so the GPU keeps room for Ollama
and the reranker). Install on the server: pip install IndicTransToolkit
"""

import re
import threading
import time

from app.core.config import settings

EN_UR_MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"
UR_EN_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"

_lock = threading.Lock()
_loaded = {}


def _processor_class():
    try:
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError:
        from IndicTransToolkit import IndicProcessor
    return IndicProcessor


def _load(name):
    with _lock:
        if name not in _loaded:
            start = time.perf_counter()
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = settings.INDICTRANS_DEVICE or "cpu"
            tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                name, trust_remote_code=True
            ).to(device)
            model.eval()
            _loaded[name] = (tokenizer, model, _processor_class()(inference=True), device)
            print(
                f"[INDICTRANS] Loaded {name} on {device} in "
                f"{time.perf_counter() - start:.2f}s",
                flush=True,
            )
        return _loaded[name]


def _translate(sentences, name, src_lang, tgt_lang):
    if not sentences:
        return []
    import torch

    tokenizer, model, processor, device = _load(name)
    batch = processor.preprocess_batch(sentences, src_lang=src_lang, tgt_lang=tgt_lang)
    inputs = tokenizer(
        batch, truncation=True, padding="longest", return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        output = model.generate(**inputs, num_beams=5, max_length=256)
    decoded = tokenizer.batch_decode(
        output, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )
    return processor.postprocess_batch(decoded, lang=tgt_lang)


SENTENCE_END = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"'\u201d)]))\s+(?=[A-Z\"'\u201c(\[])"
)


def split_sentences(text):
    """Keep line breaks; split each line into sentences."""
    lines = []
    for line in str(text).split("\n"):
        parts = [part for part in SENTENCE_END.split(line.strip()) if part.strip()]
        lines.append(parts)
    return lines


def to_urdu(text):
    """English text -> Urdu script, sentence by sentence, lines kept."""
    lines = split_sentences(text)
    flat = [sentence for line in lines for sentence in line]
    translated = iter(_translate(flat, EN_UR_MODEL, "eng_Latn", "urd_Arab"))
    return "\n".join(" ".join(next(translated) for _ in line) for line in lines)


def to_english(urdu_text):
    """Urdu script -> English (for the back-translation check)."""
    parts = [
        part for part in re.split(r"(?<=[۔.!?؟])\s+|\n+", str(urdu_text)) if part.strip()
    ]
    return " ".join(_translate(parts, UR_EN_MODEL, "urd_Arab", "eng_Latn"))
