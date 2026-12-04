"""English <-> Urdu with IndicTrans2 (ai4bharat, MIT licence).

A dedicated translation model: it only translates, it does not add
content the way a chat model does. Loaded on first use; the device is
INDICTRANS_DEVICE ("cpu" by default, so the GPU keeps room for Ollama
and the reranker). Needs: pip install sentencepiece sacremoses
(IndicTransToolkit is used when installed, SimpleProcessor otherwise).
"""

import re
import threading
import time

from app.core.config import settings

EN_UR_MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"
UR_EN_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"

_lock = threading.Lock()
_loaded = {}


class SimpleProcessor:
    """Stand-in for IndicTransToolkit.IndicProcessor (its 1.1.x release
    needs C++ build tools on Windows). Does what IndicTrans2 needs for
    English <-> Urdu: Moses tokenisation of English, spaced punctuation
    for Urdu, and the "<src_lang> <tgt_lang> " tags the model expects."""

    URDU_PUNCT = re.compile(r'([\u06d4\u061f\u060c!?.,:;"()\[\]])')

    def __init__(self, inference=True):
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

        self._norm = MosesPunctNormalizer(lang="en")
        self._tok = MosesTokenizer(lang="en")
        self._detok = MosesDetokenizer(lang="en")

    @staticmethod
    def _clean(text):
        text = str(text).replace("\u2019", "'").replace("\u2018", "'")
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        return " ".join(text.split())

    def preprocess_batch(self, sentences, src_lang, tgt_lang):
        batch = []
        for sentence in sentences:
            text = self._clean(sentence)
            if src_lang == "eng_Latn":
                text = self._tok.tokenize(
                    self._norm.normalize(text), escape=False, return_str=True
                )
            else:
                text = " ".join(self.URDU_PUNCT.sub(r" \1 ", text).split())
            batch.append(f"{src_lang} {tgt_lang} {text}")
        return batch

    def postprocess_batch(self, sentences, lang):
        out = []
        for sentence in sentences:
            text = " ".join(str(sentence).split())
            if lang == "eng_Latn":
                text = self._detok.detokenize(text.split())
            else:
                text = re.sub(r"\s+([\u06d4\u061f\u060c!?.,:;)\]])", r"\1", text)
                text = re.sub(r"([(\[])\s+", r"\1", text)
            out.append(text)
        return out


def _processor_class():
    try:
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError:
        try:
            from IndicTransToolkit import IndicProcessor
        except ImportError:
            print("[INDICTRANS] IndicTransToolkit not installed; using SimpleProcessor", flush=True)
            return SimpleProcessor
    return IndicProcessor


def _onnx_shim():
    """IndicTrans2's configuration_indictrans.py imports transformers.onnx,
    which transformers 5.x removed. Only an (unused) ONNX export class
    needs it, so a stand-in module with empty classes is enough."""
    try:
        import transformers.onnx  # noqa: F401
        return
    except ImportError:
        pass
    import sys
    import types

    class _Stub:
        def __init__(self, *args, **kwargs):
            pass

    def _getattr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (_Stub,), {})

    for module_name in ("transformers.onnx", "transformers.onnx.utils"):
        module = types.ModuleType(module_name)
        module.__getattr__ = _getattr
        sys.modules[module_name] = module
    print("[INDICTRANS] transformers.onnx missing; using a stand-in", flush=True)


def _load(name):
    with _lock:
        if name not in _loaded:
            start = time.perf_counter()
            _onnx_shim()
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
