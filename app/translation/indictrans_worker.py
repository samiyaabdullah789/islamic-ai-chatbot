"""IndicTrans2 English <-> Urdu translator (ai4bharat, MIT licence).

Standalone: imports nothing from the app, so it can run in its own small
venv with transformers 4.x (IndicTrans2's model code does not load on
transformers 5.x). The app starts it once and talks to it over
stdin/stdout, one JSON object per line:

    request:  {"op": "to_urdu" | "to_english" | "ping", "text": "..."}
    reply:    {"ok": true, "text": "..."}  or  {"ok": false, "error": "..."}

Run by hand to check it:
    venv_indictrans\\Scripts\\python app\\translation\\indictrans_worker.py --device cpu
"""

import json
import re
import sys
import threading
import time

EN_UR_MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"
UR_EN_MODEL = "ai4bharat/indictrans2-indic-en-dist-200M"

DEVICE = "cpu"
_lock = threading.Lock()
_loaded = {}


def log(message):
    print(f"[INDICTRANS] {message}", file=sys.stderr, flush=True)


class SimpleProcessor:
    """Stand-in for IndicTransToolkit.IndicProcessor (its 1.1.x release
    needs C++ build tools on Windows). Does what IndicTrans2 needs for
    English <-> Urdu: Moses tokenisation of English, spaced punctuation
    for Urdu, and the "<src_lang> <tgt_lang> " tags the model expects."""

    URDU_PUNCT = re.compile(r'([۔؟،!?.,:;"()\[\]])')

    def __init__(self, inference=True):
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

        self._norm = MosesPunctNormalizer(lang="en")
        self._tok = MosesTokenizer(lang="en")
        self._detok = MosesDetokenizer(lang="en")

    @staticmethod
    def _clean(text):
        text = str(text).replace("’", "'").replace("‘", "'")
        text = text.replace("“", '"').replace("”", '"')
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
                text = re.sub(r"\s+([۔؟،!?.,:;)\]])", r"\1", text)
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
            return SimpleProcessor
    return IndicProcessor


def _onnx_shim():
    """Only needed on transformers 5.x, which removed transformers.onnx
    (IndicTrans2's config imports it for an unused export class)."""
    try:
        import transformers.onnx  # noqa: F401
        return
    except ImportError:
        pass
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


def _load(name):
    with _lock:
        if name not in _loaded:
            start = time.perf_counter()
            _onnx_shim()
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                name, trust_remote_code=True
            ).to(DEVICE)
            model.eval()
            _loaded[name] = (tokenizer, model, _processor_class()(inference=True))
            log(f"Loaded {name} on {DEVICE} in {time.perf_counter() - start:.2f}s")
        return _loaded[name]


def _translate(sentences, name, src_lang, tgt_lang):
    if not sentences:
        return []
    import torch

    tokenizer, model, processor = _load(name)
    batch = processor.preprocess_batch(sentences, src_lang=src_lang, tgt_lang=tgt_lang)
    inputs = tokenizer(
        batch, truncation=True, padding="longest", return_tensors="pt"
    ).to(DEVICE)
    with torch.no_grad():
        output = model.generate(**inputs, num_beams=5, max_length=256)
    decoded = tokenizer.batch_decode(
        output, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )
    return processor.postprocess_batch(decoded, lang=tgt_lang)


SENTENCE_END = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"'”)]))\s+(?=[A-Z\"'“(\[])"
)


def split_sentences(text):
    """Keep line breaks; split each line into sentences."""
    lines = []
    for line in str(text).split("\n"):
        parts = [part for part in SENTENCE_END.split(line.strip()) if part.strip()]
        lines.append(parts)
    return lines


MADHHABS = "(حنفی|شافعی|مالکی|حنبلی)"

# Fiqh words IndicTrans2 gets wrong; fixed after translation.
URDU_FIXES = [
    (re.compile(r"\bحنافی\b"), "حنفی"),
    (re.compile(r"\bوجب\b"), "واجب"),
    (re.compile(MADHHABS + r" (?:اسکول|مکتب فکر|مکتبہ فکر|مکتب)\b"), r"\1 مسلک"),
    (re.compile(r"\b(?:اسکول|مکتب فکر|مکتبہ فکر|مکتب) " + MADHHABS), r"\1 مسلک"),
    (re.compile(r"\b(?:مکہ|کعبہ) کی زیارت\b"), "حج"),
]


def fix_urdu(text):
    for pattern, replacement in URDU_FIXES:
        text = pattern.sub(replacement, text)
    return text


def to_urdu(text):
    """English text -> Urdu script, sentence by sentence, lines kept."""
    lines = split_sentences(text)
    flat = [sentence for line in lines for sentence in line]
    translated = iter(_translate(flat, EN_UR_MODEL, "eng_Latn", "urd_Arab"))
    urdu = "\n".join(" ".join(next(translated) for _ in line) for line in lines)
    return fix_urdu(urdu)


def to_english(urdu_text):
    """Urdu script -> English (for the back-translation check)."""
    parts = [
        part for part in re.split(r"(?<=[۔.!?؟])\s+|\n+", str(urdu_text)) if part.strip()
    ]
    return " ".join(_translate(parts, UR_EN_MODEL, "urd_Arab", "eng_Latn"))


OPS = {"to_urdu": to_urdu, "to_english": to_english, "ping": lambda text: "pong"}


def main():
    global DEVICE
    if "--device" in sys.argv:
        DEVICE = sys.argv[sys.argv.index("--device") + 1] or "cpu"
    # Replies go to the real stdout; anything a library prints goes to
    # stderr so it cannot break the JSON lines.
    replies = sys.stdout
    sys.stdout = sys.stderr
    log(f"Worker ready (device={DEVICE})")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            reply = {"ok": True, "text": OPS[request["op"]](request.get("text", ""))}
        except Exception as error:  # reply instead of dying
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        # ensure_ascii keeps the pipe ASCII-only, whatever the Windows code page.
        replies.write(json.dumps(reply, ensure_ascii=True) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
