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


def _device_for(name):
    """The Urdu -> English model only runs the back-translation check, so it
    stays on the CPU and leaves ~0.8 GB of the 11 GB card to qwen (seen:
    10608 MiB used with both models on the GPU, qwen prompt reading slowed)."""
    return "cpu" if name == UR_EN_MODEL else DEVICE


def _load(name):
    with _lock:
        if name not in _loaded:
            start = time.perf_counter()
            _onnx_shim()
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = _device_for(name)
            tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                name, trust_remote_code=True
            ).to(device)
            model.eval()
            _loaded[name] = (tokenizer, model, _processor_class()(inference=True))
            log(f"Loaded {name} on {device} in {time.perf_counter() - start:.2f}s")
        return _loaded[name]


def _translate(sentences, name, src_lang, tgt_lang, protect=False):
    if not sentences:
        return []
    tokenizer, model, processor = _load(name)
    batch = processor.preprocess_batch(sentences, src_lang=src_lang, tgt_lang=tgt_lang)
    if not protect:
        return _generate(batch, tokenizer, model, processor, tgt_lang)
    protected = [protect_terms(text) for text in batch]
    out = _generate([text for text, _ in protected], tokenizer, model, processor, tgt_lang)
    retry = []
    for index, ((_, terms), text) in enumerate(zip(protected, out)):
        restored = restore_terms(text, terms)
        if restored is None:
            retry.append(index)
        else:
            out[index] = restored
    if retry:
        # Second try before giving up the terms: shorter pieces (split at
        # , ; :) keep their placeholders more often; a sentence with no such
        # break is tried again with greedy decoding.
        still_lost = []
        for index in retry:
            restored = _retry_protected(
                sentences[index], tokenizer, model, processor, src_lang, tgt_lang
            )
            if restored is None:
                still_lost.append(index)
            else:
                out[index] = restored
        log(
            f"Placeholders lost in {len(retry)} sentence(s); "
            f"{len(retry) - len(still_lost)} kept on retry, "
            f"{len(still_lost)} translated plainly"
        )
        if still_lost:
            plain = _generate([batch[i] for i in still_lost], tokenizer, model, processor, tgt_lang)
            for index, text in zip(still_lost, plain):
                out[index] = text
    return out


CLAUSE_BREAK = re.compile(r"(?<=[,;:])\s+")


def _retry_protected(sentence, tokenizer, model, processor, src_lang, tgt_lang):
    """Translate one sentence again with placeholders; None if lost again."""
    clauses = [part for part in CLAUSE_BREAK.split(str(sentence)) if part.strip()]
    beams = 5 if len(clauses) > 1 else 1
    batch = processor.preprocess_batch(clauses, src_lang=src_lang, tgt_lang=tgt_lang)
    protected = [protect_terms(text) for text in batch]
    out = _generate(
        [text for text, _ in protected], tokenizer, model, processor, tgt_lang, num_beams=beams
    )
    restored = [restore_terms(text, terms) for (_, terms), text in zip(protected, out)]
    if any(text is None for text in restored):
        return None
    return " ".join(restored)


def _generate(batch, tokenizer, model, processor, tgt_lang, num_beams=5):
    import torch

    inputs = tokenizer(
        batch, truncation=True, padding="longest", return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, num_beams=num_beams, max_length=256)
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


# Islamic terms IndicTrans2 spells by sound (wudu -> ووڈو, zakat -> زرخیزی).
# Before translation each one becomes a placeholder <ID1>, <ID2>... (the
# model copies these through), then the placeholder becomes the Urdu word.
# Matched on Moses-tokenised English, where "Shafi'i" is "Shafi 'i".
Q = r"\s?['\u2019`]?\s?"  # optional apostrophe, as Moses leaves it
TERMS = [
    # Fiqh phrases scripts/glossary_check.py showed IndicTrans2 getting wrong
    # (body cavity -> کھوپڑی, expiation -> معافی, dowry -> جہیز ...).
    # Longer phrases first: the first alternative that matches wins.
    (r"prostrations? of forgetfulness", "سجدۂ سہو"),
    # Second glossary_check round: the 15 terms still translated loosely.
    (r"funeral prayers?|janazah? prayers?", "نمازِ جنازہ"),
    (r"friday (?:sermon|khutbah?)", "جمعہ کا خطبہ"),
    (r"sermons?|khutbah?", "خطبہ"),
    (r"congregational prayers?", "باجماعت نماز"),
    (r"prostrations?|sajdah?", "سجدہ"),
    (r"bowing|ruku", "رکوع"),
    (r"minor (?:ritual )?impurity", "حدث"),
    (r"filth|najas(?:a|ah)", "نجاست"),
    (r"marriage contract|contract of marriage|nikah?", "نکاح"),
    (r"(?:marriage |legal )?guardians?", "ولی"),
    (r"(?:baseless )?misgivings|waswas(?:a|ah)?", "وسوسے"),
    (r"oaths?", "قسم"),
    # Seen: "niyyat" -> "نیایت (نیت)". The month gets a shadda so its Roman
    # spelling (Muharram) differs from محرم = unmarriageable kin (mahram).
    (r"niyy?a(?:h|t)?|niyat", "نیت"),
    (r"muharr?am", "محرّم"),
    (r"dry ablution", "تیمم"),
    (r"(?:ritual |purificatory )?ablution", "وضو"),
    (r"(?:ritual|purificatory) bath", "غسل"),
    (r"major ritual impurity", "جنابت"),
    (r"ritually pure", "پاک"),
    (r"post\s?-?\s?natal bleeding|postnatal bleeding", "نفاس"),
    (r"(?:irregular|abnormal) bleeding", "استحاضہ"),
    (r"pre\s?-?\s?(?:seminal|sexual|ejaculatory) fluid", "مذی"),
    (r"(?:valid )?footgear|leather socks|khuffs?", "موزے"),
    (r"nakedness", "ستر"),
    # Seen: "grow her nails" -> "کیل اگانا" (metal nails, growing crops).
    (r"grow(?:s|ing)? (?:(?:her|his|their|one" + Q + r"s|the) )?(?:own )?(?:finger|toe)?nails(?: out| long)?", "ناخن بڑھانا"),
    (r"(?:finger|toe)?nails", "ناخن"),
    (r"cycles? of prayer", "رکعت"),
    (r"call to prayer", "اذان"),
    (r"communal obligation", "فرضِ کفایہ"),
    (r"personal obligation", "فرضِ عین"),
    (r"(?:body|bodily) cavit(?:y|ies)", "جوف"),
    (r"expiatory payments?", "فدیہ"),
    (r"expiations?", "کفارہ"),
    (r"kaff(?:a|aa)ra(?:h|t)?", "کفارہ"),
    # "make up (qada')" -> "قضا (قادا)" when the Arabic word was not protected.
    (r"qa(?:dh?|z)a", "قضا"),
    (r"zakatable\s?-?\s?minimum", "نصاب"),
    (r"lesser pilgrimage", "عمرہ"),
    (r"pilgrimage", "حج"),
    (r"religious vow|vow", "نذر"),
    (r"impermissible", "ناجائز"),
    (r"unlawful", "حرام"),
    (r"lawful", "حلال"),
    (r"prohibitively disliked", "مکروہ تحریمی"),
    (r"(?:slightly|somewhat|mildly) disliked", "مکروہ تنزیہی"),
    (r"disliked", "مکروہ"),
    (r"recommended", "مستحب"),
    (r"(?:confirmed|emphasized|emphasised) sunnah?", "سنتِ مؤکدہ"),
    (r"unmarriageable kin", "محرم"),
    (r"dowry", "مہر"),
    (r"waiting period", "عدت"),
    (r"irrevocable divorce", "طلاقِ بائن"),
    (r"revocable divorce", "طلاقِ رجعی"),
    (r"disbelievers?|unbelievers?", "کافر"),
    (r"polytheism", "شرک"),
    (r"backbiting", "غیبت"),
    (r"(?:reprehensible )?innovation", "بدعت"),
    (r"jurists", "فقہاء"),
    (r"sacred law", "شریعت"),
    (r"legal standard", "شرعی اصول"),
    (r"consensus", "اجماع"),
    (r"analogical reasoning|analogy", "قیاس"),
    (r"rigorously authentic", "صحیح"),
    (r"wudh?u|wuzu|wudoo", "وضو"),
    (r"ghusl", "غسل"),
    (r"tayammum", "تیمم"),
    (r"witr", "وتر"),
    (r"zaka(?:a?t|h)", "زکوٰۃ"),
    (r"sadaqa(?:h|t)?", "صدقہ"),
    (r"zakat" + Q + r"ul" + Q + r"fitr|fitrah?", "فطرہ"),
    (r"shafi" + Q + r"i|shafii|shafi", "شافعی"),
    (r"hanafi", "حنفی"),
    (r"maliki", "مالکی"),
    (r"hanbali", "حنبلی"),
    (r"madh?hab", "مسلک"),
    (r"ka" + Q + r"bah?|kaaba", "کعبہ"),
    (r"qiblah?", "قبلہ"),
    (r"sunnah?|sunnat", "سنت"),
    (r"wajib", "واجب"),
    (r"fard|farz", "فرض"),
    (r"haram", "حرام"),
    (r"halal", "حلال"),
    (r"makruh", "مکروہ"),
    (r"make\s?-?\s?up|made up|making up", "قضا"),
    (r"sal(?:ah|at|aah)", "نماز"),
    # "Rakaah" was not matched and came out as "رقہ".
    (r"rak" + Q + r"(?:ah|at|a)s?|raka" + Q + r"(?:at|ah)s?", "رکعت"),
    # Seen: "the Salaat is terminated by the Salaam" -> "سلام کے ذریعے سلام".
    (r"sala" + Q + r"(?:a?t|a?h)", "نماز"),
    (r"hajj", "حج"),
    (r"umrah", "عمرہ"),
    (r"ihram", "احرام"),
    (r"tawaf", "طواف"),
    (r"ramad(?:h)?an", "رمضان"),
    (r"suhoor|suhur|sehri", "سحری"),
    (r"iftar", "افطار"),
    (r"fajr", "فجر"),
    (r"dhuhr|zuhr", "ظہر"),
    (r"asr", "عصر"),
    (r"maghrib", "مغرب"),
    (r"isha", "عشاء"),
    (r"adhan|azan", "اذان"),
    (r"iqamah?", "اقامت"),
    (r"janazah?", "جنازہ"),
    (r"nikah", "نکاح"),
    (r"talaq", "طلاق"),
    (r"iddah?", "عدت"),
    (r"mahr", "مہر"),
    (r"shirk", "شرک"),
    (r"hadiths?|ahadith", "حدیث"),
    (r"qur" + Q + r"an|koran", "قرآن"),
    (r"qurbani|udh?iyy?ah?", "قربانی"),
    (r"nisa+b", "نصاب"),
]
TERM_PATTERN = re.compile(
    r"\b(?:" + "|".join(f"({pattern})" for pattern, _ in TERMS) + r")\b", re.I
)
# IndicTrans2 often drops the closing ">" ("<ID1 میں ..."), so it is optional.
# The model sometimes closes (or opens) a placeholder with "]" instead
# of ">": "<ID1]" left a stray "]" in the Urdu ("وتر] نماز").
PLACEHOLDER = re.compile(r"[<\[]\s*ID\s*(\d+)(?:\s*[>\]])?")


def protect_terms(text):
    """Return (text with <IDn> placeholders, {n: Urdu word})."""
    terms = {}

    def swap(match):
        index = next(i for i, group in enumerate(match.groups()) if group)
        number = len(terms) + 1
        terms[number] = TERMS[index][1]
        return f"<ID{number}>"

    return TERM_PATTERN.sub(swap, text), terms


def restore_terms(text, terms):
    """Put the Urdu words back; None if a placeholder went missing."""
    found = [int(number) for number in PLACEHOLDER.findall(text)]
    if sorted(found) != sorted(terms):
        return None
    return PLACEHOLDER.sub(lambda match: terms[int(match.group(1))], text)


MADHHABS = "(حنفی|شافعی|مالکی|حنبلی)"

# Fiqh words IndicTrans2 gets wrong; fixed after translation.
URDU_FIXES = [
    # Sound spellings seen when a sentence was translated without placeholders.
    (re.compile(r"\bشافی\b"), "شافعی"),
    (re.compile(r"\b(?:ووڈو|وڈو|وودو)\b"), "وضو"),
    # Seen: "qibla" -> "کبلہ".
    (re.compile(r"\bکبلہ\b"), "قبلہ"),
    (re.compile(r"\b(?:گھوسل|غوسل)\b"), "غسل"),
    (re.compile(r"\bودر\b"), "وتر"),
    (re.compile(r"\bزکایت\b"), "زکوٰۃ"),
    (re.compile(r"\bسنّا\b"), "سنت"),
    (re.compile(r"\bحنافی\b"), "حنفی"),
    (re.compile(r"\b(?:تیایمم|تییمم|تایمم|تیاموم)\b"), "تیمم"),
    # Seen: basmala -> "باسمالا".
    (re.compile(r"\b(?:باسمالا|باسملہ|بسملا|باسمالہ)\b"), "بسم اللہ"),
    # Seen: suhur -> "(سہور)".
    (re.compile(r"\b(?:سہور|سحور)\b"), "سحری"),
    (re.compile(r"\bوجب\b"), "واجب"),
    (re.compile(MADHHABS + r" (?:اسکول|مکتب فکر|مکتبہ فکر|مکتب)\b"), r"\1 مسلک"),
    (re.compile(r"\b(?:اسکول|مکتب فکر|مکتبہ فکر|مکتب) " + MADHHABS), r"\1 مسلک"),
    (re.compile(r"\b(?:مکہ|کعبہ) کی زیارت\b"), "حج"),
    # Zakat is paid, not read: "زکاۃ پڑھتے ہیں" -> "زکوٰۃ ادا کرتے ہیں".
    (re.compile(r"\b(?:زکوٰۃ|زکاۃ|زکات) پڑھ"), "زکوٰۃ ادا کر"),
    (re.compile(r"\bزکاۃ\b"), "زکوٰۃ"),
    # Seen: nisab -> "نساب", "zakatable minimum" -> "ذکا قابل کم از کم".
    (re.compile(r"\bنساب\b"), "نصاب"),
    (re.compile(r"\b(?:ذکا|زکا|زکوٰۃ|زکات) ?قابل کم از کم\b"), "زکوٰۃ کا نصاب"),
    # Seen (glossary check): "fast" -> "فاسٹ", Isha -> "ایشا", "باطل نہیں بناتا".
    (re.compile(r"\bفاسٹ\b"), "روزہ"),
    # Seen: "an expiation would not be due" -> "کفارہ واجب الادا نہیں" (adds wajib).
    (re.compile(r"\bواجب الادا\b"), "لازم"),
    # Moses leaves the apostrophe of "qada'" behind: "قضا '".
    (re.compile(r"(قضا|کفارہ) ?['’]"), r"\1"),
    (re.compile(r"\bایشا\b"), "عشاء"),
    (re.compile(r"\bباطل نہیں بنات([اےی])\b"), r"باطل نہیں کرت\1"),
    (re.compile(r"\bباطل بنات([اےی])\b"), r"باطل کر دیت\1"),
    # "رسمی غسل (غسل)" -> "رسمی غسل"
    (re.compile(r"(\S+) \(\1\)"), r"\1"),
    # Seen (sleep answer): "reclining or lying down" -> "لیٹے ہوئے یا لیٹے ہوئے".
    # Not "دو یا دو سے زیادہ" (two or more).
    (re.compile(r"\b(\S+(?: \S+)?) یا \1\b(?! (?:سے|کے|کی|کا)\b)"), r"\1"),
    # Seen: "وضو′ باطل" - a stray prime left after a word.
    (re.compile(r"(?<=[\u0600-\u06FF])\s?\u2032"), ""),
    # Seen: "یہ'غیر مستحکم'نیند" - quotes glued to the words around them.
    (re.compile(r"([\u0600-\u06FF])\s?['‘’]([^'‘’\n]{1,40}?)['‘’]\s?([\u0600-\u06FF])"), r"\1 '\2' \3"),
]


def fix_urdu(text):
    for pattern, replacement in URDU_FIXES:
        text = pattern.sub(replacement, text)
    return text


# Wrong words that are real Urdu words elsewhere, so fixed only when the
# English sentence has the term. Seen: zakat -> زرخیزی (fertility),
# "make up the fast" -> میک اپ.
# (English has, English must not have, wrong Urdu, right Urdu).
# Seen: "five obligatory prayers" -> "پانچ دعائیں واجب" (prayers became
# supplications, fard became wajib).
NO_DUA = re.compile(r"\bsupplicat|\bdu.?as?\b|\binvocation", re.I)
NO_WAJIB = re.compile(r"\bwajib\b|\bnecessary\b|\boperationally\b", re.I)
CONTEXT_FIXES = [
    (re.compile(r"\bzaka(?:a?t|h)\b", re.I), None,
     re.compile(r"\b(?:زرخیزی|زکایت|زکات)\b"), "زکوٰۃ"),
    (re.compile(r"\bmake\s?-?\s?ups?\b|\bmade up\b|\bmaking up\b", re.I), None,
     re.compile(r"میک\s?اپ"), "قضا"),
    (re.compile(r"\bprayers\b", re.I), NO_DUA, re.compile(r"\bدعائیں\b"), "نمازیں"),
    (re.compile(r"\bprayers\b", re.I), NO_DUA, re.compile(r"\bدعاؤں\b"), "نمازوں"),
    (re.compile(r"\bprayer\b", re.I), NO_DUA, re.compile(r"\bدعا\b"), "نماز"),
    (re.compile(r"\b(?:obligatory|compulsory|mandatory|fard|farz)\b", re.I), NO_WAJIB,
     re.compile(r"\bواجب\b"), "فرض"),
    # Seen: "When you wish to pray" -> "جب آپ دعا کرنا چاہتے ہیں".
    (re.compile(r"\bpray(?:s|ed|ing)?\b", re.I), NO_DUA, re.compile(r"\bدعا کر"), "نماز پڑھ"),
    # Seen: "obligatory acts of wudu" -> "وضو کی لازمی حرکات".
    (re.compile(r"\b(?:obligatory|integral) (?:acts|actions)\b", re.I), None,
     re.compile(r"\bلازمی (?:حرکات|اعمال|افعال)\b"), "فرائض"),
    (re.compile(r"\b(?:obligatory|integral) (?:acts|actions)\b", re.I), None,
     re.compile(r"\bکی فرائض\b"), "کے فرائض"),
    # Seen: "make up the fast later" -> "بعد میں روزہ بھر سکتا ہے".
    (re.compile(r"\bmake\s?-?\s?ups?\b|\bmade up\b|\bmaking up\b", re.I), None,
     re.compile(r"\bروزہ بھر"), "روزے کی قضا کر"),
    (re.compile(r"\bmake\s?-?\s?ups?\b|\bmade up\b|\bmaking up\b", re.I), None,
     re.compile(r"\bروزے بھر"), "روزوں کی قضا کر"),
    # Seen: "this dispensation that Allah has given" -> "اس حکم".
    (re.compile(r"\bdispensations?\b", re.I), None, re.compile(r"\bحکم\b"), "رخصت"),
    # Seen: "only by intentions" -> "صرف ارادوں سے" (niyyah is نیت).
    # Seen: "Intend to lift ..." -> "... ختم کرنے کا ارادہ".
    (re.compile(r"\bintend\w*\b|\bintentions?\b", re.I), None, re.compile(r"\bکا ارادہ\b"), "کی نیت"),
    (re.compile(r"\bintentions?\b", re.I), None, re.compile(r"\bارادے\b"), "نیت"),
    (re.compile(r"\bintentions?\b", re.I), None, re.compile(r"\bارادوں\b"), "نیتوں"),
    (re.compile(r"\bintend\w*\b|\bintentions?\b", re.I), None, re.compile(r"\bارادہ\b"), "نیت"),
    # Seen: "they must repent" -> "پچھتاوا کرنا چاہیے".
    (re.compile(r"\brepent\w*\b|\brepentance\b", re.I), None, re.compile(r"\bپچھتاوا\b"), "توبہ"),
    # Seen: "a believing servant" -> "کوئی وفادار نوکر".
    (re.compile(r"\bbelieving (?:servant|slave)\b", re.I), None,
     re.compile(r"\bوفادار (?:نوکر|خادم|غلام)\b"), "مومن بندہ"),
    (re.compile(r"\bhadiths?\b|\bahadith\b", re.I), None, re.compile(r"\bروایات\b"), "احادیث"),
    # Seen: "pre-fard sunna of Fajr is two rak'ats" -> "پری فرد سنہ دو راکٹ".
    (re.compile(r"\bpre-?\s?fard\b", re.I), None, re.compile(r"\bپری[- ]?فرد\b"), "فرض سے پہلے کی"),
    (re.compile(r"\bpre-?\s?fard\b", re.I), None, re.compile(r"\bکا فرض سے پہلے کی\b"), "کے فرض سے پہلے کی"),
    (re.compile(r"\bfard\b", re.I), None, re.compile(r"\bفرد\b"), "فرض"),
    (re.compile(r"\bsunn(?:a|ah|at)\b", re.I), None, re.compile(r"\b(?:سنہ|سننا|سنا)\b"), "سنت"),
    (re.compile(r"\brak[`'’]?a(?:t|h)?s?\b|\brakat\b", re.I), None, re.compile(r"\bراکٹوں\b"), "رکعتوں"),
    (re.compile(r"\brak[`'’]?a(?:t|h)?s?\b|\brakat\b", re.I), None, re.compile(r"\bراکٹس?\b"), "رکعت"),
    # Seen: "make up the missed fasts" -> "چھوٹے ہوئے روزے پورے کرنے".
    (re.compile(r"\bmake\s?-?\s?ups?\b|\bmade up\b|\bmaking up\b", re.I), None,
     re.compile(r"\bروزے پورے کر"), "روزوں کی قضا کر"),
    (re.compile(r"\bmake\s?-?\s?ups?\b|\bmade up\b|\bmaking up\b", re.I), None,
     re.compile(r"\bروزہ پورا کر"), "روزے کی قضا کر"),
    # Seen: "make up the days" -> "دنوں کی تلافی".
    (re.compile(r"\bmake\s?-?\s?ups?\b|\bmade up\b|\bmaking up\b", re.I), None,
     re.compile(r"\bتلافی\b"), "قضا"),
    # Seen: "dry ablution (tayammum)" -> "خشک غسل (تیایمم)".
    (re.compile(r"\bdry ablution\b|\btayamm?um\b", re.I), None,
     re.compile(r"\bخشک (?:غسل|وضو)\b"), "تیمم"),
    # Seen: "prophetic tradition" -> "پیشن گوئی کی روایت" (prophecy).
    (re.compile(r"\bprophetic\b", re.I), None, re.compile(r"\bپیشن ?گوئی کی روایت\b"), "حدیث"),
    (re.compile(r"\bprophetic\b", re.I), None, re.compile(r"\bپیشن ?گوئی\b"), "نبوی"),
    # Seen: "lift the state of ritual impurity" -> "رسمی نجاست کی حالت کو بلند کرنے".
    (re.compile(r"\britual impurity\b", re.I), None, re.compile(r"\bرسمی نجاست\b"), "ناپاکی"),
    (re.compile(r"\blift\w*\b", re.I), None, re.compile(r"\bبلند کر"), "دور کر"),
    # Seen: "strike the earth" -> "زمین ... مار دیں" (hit/kill the ground).
    (re.compile(r"\bstrike\b.*\b(?:earth|ground)\b", re.I), None, re.compile(r"\bمار دیں\b"), "پر ہاتھ ماریں"),
    (re.compile(r"\bstrike\b.*\b(?:earth|ground)\b", re.I), None, re.compile(r"\bمارتے ہیں\b"), "پر ہاتھ مارتے ہیں"),
    (re.compile(r"\bstrike\b.*\b(?:earth|ground)\b|\bstrike\b.*\bequivalent\b", re.I), None,
     re.compile(r"\bسے دوسری بار ٹکرائیں\b"), "پر دوسری بار ہاتھ ماریں"),
    # Seen: "ghusl being obligatory" -> "غسل کے لازمی ہونے" (fard is فرض).
    # Runs after the "obligatory acts" -> فرائض rules above.
    (re.compile(r"\b(?:obligatory|fard|farz)\b", re.I), NO_WAJIB, re.compile(r"\bلازمی\b"), "فرض"),
    # Seen: "with or without pleasure" -> "خوشی", "wet dream" -> "گیلے خواب".
    (re.compile(r"\bpleasure\b", re.I), None, re.compile(r"\bخوشی\b"), "لذت"),
    (re.compile(r"\bwet dreams?\b", re.I), None, re.compile(r"\bگیلے خواب(?:وں)?\b"), "احتلام"),
    # Seen (prayer answer): "offensive" (fiqh: makruh) -> "جارحانہ", "absentmindedly" ->
    # "غیر ذہنیت سے", "two steps" (walking) -> "دو مراحل", "by common acknowledgment" -> "عام اعتراف کے ذریعے".
    (re.compile(r"\boffensive\b", re.I), None, re.compile(r"\bجارحانہ\b"), "مکروہ"),
    (re.compile(r"\babsent-?mindedly\b", re.I), None, re.compile(r"\bغیر ذہنیت سے\b"), "بے دھیانی میں"),
    (re.compile(r"\b(?:one|two|three|\d+) (?:consecutive )?steps?\b", re.I), None,
     re.compile(r"\b(ایک|دو|تین|\d+) (?:لگاتار )?مراحل\b"), r"\1 قدم"),
    (re.compile(r"\bcommon(?:ly)? acknowledg", re.I), None, re.compile(r"\bعام اعتراف کے ذریعے\b"), "عرفِ عام میں"),
    (re.compile(r"\binvalidat", re.I), None, re.compile(r"\bکالعدم نہیں مانتا\b"), "باطل نہیں کرتا"),
    # Seen: "is not invalidated by" -> "سے غلط نہیں ہے", "invalidates the prayer" -> "کالعدم قرار دیتا".
    (re.compile(r"\bnot invalidated\b", re.I), None, re.compile(r"\bسے غلط نہیں ہے\b"), "سے باطل نہیں ہوتی"),
    (re.compile(r"\binvalidat", re.I), None, re.compile(r"\bکالعدم قرار دیتا\b"), "باطل کر دیتا"),
    (re.compile(r"\binvalidat", re.I), None, re.compile(r"\bکالعدم قرار دیتی\b"), "باطل کر دیتی"),
    # Seen: "qurbani is wajib" -> "قرآن ... واجب" (placeholder lost).
    (re.compile(r"\bqurbani\b|\budh?iyy?ah?\b|\bsacrific", re.I),
     re.compile(r"\bqur.?a?an\b|\bkoran\b|\bverse\b|\bsurah?\b", re.I),
     re.compile(r"\bقرآن\b"), "قربانی"),
    # Seen (conditions of qurbani/zakat): "sane, mature, a resident" ->
    # "سمجھدار، پختہ، رہائشی"; "above and beyond" -> "سے اوپر اور اس سے آگے".
    (re.compile(r"\bsane\b", re.I), None, re.compile(r"\bسمجھدار\b"), "عاقل"),
    (re.compile(r"\bmature\b|\badult\b", re.I), None, re.compile(r"\bپختہ\b"), "بالغ"),
    (re.compile(r"\bresident\b", re.I), None, re.compile(r"\bرہائشی\b"), "مقیم"),
    (re.compile(r"\babove and beyond\b", re.I), None, re.compile(r"سے اوپر اور اس سے آگے"), "سے زائد"),
    # Seen (crypto answer): "Ask the people of remembrance" -> "لوگوں سے یاد کرنے کے لیے پوچھیں",
    # "expert scholar" -> "ماہر اسکالر", "trading in specific instruments" -> "آلات" (tools).
    (re.compile(r"\bpeople of (?:remembrance|dhikr|knowledge)\b", re.I), None,
     re.compile(r"\bلوگوں سے یاد کرنے کے لیے پوچھ\w*"), "اہلِ ذکر سے پوچھ لو"),
    (re.compile(r"\bscholars?\b", re.I), None, re.compile(r"\bاسکالر(?:ز|وں)?\b"), "عالم"),
    (re.compile(r"\b(?:trading|financial)\b.*\binstruments?\b", re.I), None,
     re.compile(r"\bآلات\b"), "مالیاتی آلات"),
    (re.compile(r"\bruling\b", re.I), None, re.compile(r"\bفیصلہ\b"), "حکم"),
    # Seen: "the validity of one's wudu" -> "وضو کی صداقت" (truthfulness).
    (re.compile(r"\bvalidity\b", re.I), None, re.compile(r"\bصداقت\b"), "درستگی"),
    # Seen: "Believers!" -> "اے ایمانو!".
    (re.compile(r"\bbelievers\b", re.I), None, re.compile(r"\bاے ایمانو\b"), "اے ایمان والو"),
    # Seen (wudu answer): "nullifies wudu" -> "کالعدم قرار دیتا", "private parts" -> "نجی حصوں",
    # "skin-to-skin contact" -> "جلد سے جلد کا رابطہ" (reads as "as soon as possible"),
    # "ablution" -> "غسل" (ghusl is a different act).
    (re.compile(r"\bnullif|\bvoid|\bbreaks?\b|\binvalidat", re.I), None,
     re.compile(r"\bکالعدم قرار (دیت[اےی]|دے)\b"), r"باطل کر \1"),
    (re.compile(r"\bnullif|\bvoid|\bbreaks?\b|\binvalidat", re.I), None,
     re.compile(r"\bکالعدم\b"), "باطل"),
    (re.compile(r"\bprivate parts?\b", re.I), None,
     re.compile(r"\bنجی (?:حصوں|حصے|حصہ|اعضاء|اعضا)\b"), "شرمگاہ"),
    (re.compile(r"\bskin\b", re.I), None,
     re.compile(r"\bجلد سے جلد کا (?:رابطہ|رابطے|لمس)\b"), "جلد کا جلد سے براہِ راست چھونا"),
    (re.compile(r"\bskin\b", re.I), None,
     re.compile(r"\bجلد سے جلد\b"), "جلد کا جلد سے"),
    (re.compile(r"\bablution\b|\bwud?h?u\b|\bwuzu\b", re.I),
     re.compile(r"\bghusl\b|\bbath|\bshower\b|\bwhole body\b|\bjanabah?\b|\bmenstru", re.I),
     re.compile(r"\bغسل\b"), "وضو"),
    # Seen when placeholders were lost: Fajr -> "فرج"/"فخر", "without ablution"
    # -> "بغیر صابن", "render the fast invalid" -> "غلط نہیں بناتا".
    (re.compile(r"\bfajr\b", re.I), None, re.compile(r"\b(?:فرج|فخر)\b"), "فجر"),
    (re.compile(r"\bablution\b|\bwud?h?u\b", re.I), re.compile(r"\bsoap", re.I),
     re.compile(r"\bصابن\b"), "وضو"),
    (re.compile(r"\binvalid", re.I), None, re.compile(r"\bغلط نہیں بنات([اےی])\b"), r"باطل نہیں کرت\1"),
    # Seen (sleep answer): "wudu is not invalidated" -> "وضو غلط نہیں ہے".
    (re.compile(r"\binvalid", re.I), None, re.compile(r"\bغلط (نہیں )?(ہے|ہوگی|ہوگا|ہو جاتی|ہو جاتا|ہوتی|ہوتا)"), r"باطل \1\2"),
    # Seen (kaffara answer): "feed sixty unfortunate" -> "ساٹھ بدقسمت",
    # "Zihar" -> "زیہار".
    (re.compile(r"\bfeed\w*\b.*\b(?:unfortunate|needy|poor|underprivileged)\b", re.I), None,
     re.compile(r"\b(?:بدقسمت|پسماندہ|ضرورت مند)(?: (?:افراد|لوگوں|لوگ))?\b"), "مسکین"),
    (re.compile(r"\bzih(?:a|aa)r\b", re.I), None, re.compile(r"\b(?:زیہار|زہار|ظہر)\b"), "ظہار"),
    # Second glossary_check round: "This hadith is weak" -> "کمزور",
    # "the prayer is shortened during travel" -> "مختصر".
    (re.compile(r"\bhadith|\bnarrations?\b|\bchains?\b", re.I), None, re.compile(r"\bکمزور\b"), "ضعیف"),
    (re.compile(r"\bshorten", re.I), re.compile(r"\bsurah|\brecit", re.I), re.compile(r"\bمختصر\b"), "قصر"),
    # Seen: "a clot of blood" -> "خون کا جمنہ".
    (re.compile(r"\bclots?\b", re.I), None, re.compile(r"\bخون کا جمنہ\b"), "جما ہوا خون"),
    (re.compile(r"\bclots?\b", re.I), None, re.compile(r"\bجمنہ\b"), "لوتھڑا"),
    # Seen: "such a prayer would have to be made up" -> "نماز کو بنانا پڑے گا".
    (re.compile(r"\bmake\s?-?\s?ups?\b|\bmade up\b|\bmaking up\b", re.I), None,
     re.compile(r"\b(نماز|نمازوں|نمازیں|روزہ|روزے|روزوں)(?: کو)? (?:بنانا|بنانی|بنانے) (پڑے|پڑیں|ہو|ہوں) ?گ[اےی]"),
     lambda m: m.group(1) + " کی قضا کرنی " + ("پڑے گی" if m.group(2).startswith("پڑ") else "ہوگی")),
]


def fix_in_context(english, urdu):
    for english_term, unless, wrong, right in CONTEXT_FIXES:
        if english_term.search(english) and not (unless and unless.search(english)):
            urdu = wrong.sub(right, urdu)
    return urdu


# English spellings normalised before translation. Seen: "Shafi’ Imam"
# (apostrophe without the final i) -> "شافعی 'امام".
ENGLISH_FIXES = [
    (re.compile(r"\b(Shafi)['\u2019`](?!i)", re.I), r"\1'i"),
]


def to_urdu(text):
    """English text -> Urdu script, sentence by sentence, lines kept."""
    for pattern, replacement in ENGLISH_FIXES:
        text = pattern.sub(replacement, text)
    lines = split_sentences(text)
    flat = [sentence for line in lines for sentence in line]
    urdu = _translate(flat, EN_UR_MODEL, "eng_Latn", "urd_Arab", protect=True)
    translated = iter(fix_in_context(en, ur) for en, ur in zip(flat, urdu))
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
        request = None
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
        _free_gpu_cache(request.get("op") if isinstance(request, dict) else None)


def _free_gpu_cache(op):
    """Give PyTorch's cached GPU memory back after each request.

    qwen (Ollama) shares the 11 GB card; when the card fills, Windows moves
    work to system RAM and qwen slows ~5x (seen: 11035 MiB used, prompt
    reading 870 -> 140 tok/s). The models stay loaded; only the cache goes.
    """
    if not str(DEVICE).startswith("cuda") or op == "ping":
        return
    try:
        import torch

        torch.cuda.empty_cache()
        if op == "to_urdu":
            log(
                f"GPU memory: {torch.cuda.memory_allocated() / 2**20:.0f} MiB in use, "
                f"{torch.cuda.memory_reserved() / 2**20:.0f} MiB reserved"
            )
    except Exception as error:  # never let this break a reply
        log(f"GPU cache not freed: {error}")


if __name__ == "__main__":
    main()
