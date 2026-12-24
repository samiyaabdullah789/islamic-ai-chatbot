import asyncio
import json
import re
import time
from app.rag.reranker import rag_reranker
from app.core.config import settings
from app.llm.client import ollama_client


class TranslationMixin:
    """Urdu / Roman Urdu translation of the verified answer."""

    # Phase 2 (Urdu): terms the answer translation must render correctly.
    # (English pattern, Roman Urdu word, Urdu word, accepted Roman Urdu,
    #  accepted Urdu, must appear). Seen errors: "pilgrimage to the Ka'ba"
    # -> "ka'ba ki pujan", "innocent soul" -> "بے گناہ جانور", "Hanafi"
    # -> "ہانفی", "ablution" -> "ablaad".
    TRANSLATION_TERMS = (
        (r"\ballah\b", "Allah", "اللہ", r"\ballah\b", r"الل[ہّٰ]", True),
        (r"\bprophet\b|\bmessenger\b|\bapostle\b", "Nabi ﷺ", "نبی ﷺ",
         r"\bnabi\b|\brasoo?l|\bpaighambar|\bpayghambar|\bhuzoo?r|ﷺ|\bprophet\b|\bmessenger\b",
         r"نبی|رسول|پیغمبر|حضور|ﷺ", True),
        (r"\bpray(?:er|ers|ing)?\b|\bsalah\b|\bsalat\b", "namaz", "نماز",
         r"\bnam(?:a|aa)z|\bsal(?:a|aa)h?t?\b|\bdua\b|\bibadat", r"نماز|صلا|دعا|عبادت", True),
        (r"\bfast(?:s|ing|ed)?\b", "roza", "روزہ", r"\broz", r"روز", True),
        # "dry ablution" is tayammum, not wudu.
        (r"\bwudu\b|\bwudhu\b|(?<!dry )\bablution\b", "wuzu", "وضو",
         r"\bw[uo]z[uo]+\b|\bwudh?u\b|\bwazu\b", r"وضو", True),
        (r"\bghusl\b", "ghusl", "غسل", r"\bghusl\b", r"غسل", True),
        (r"\bzaka[th]\b|\balms\b", "zakat", "زکوٰۃ", r"\bzak(?:a|aa)[th]", r"زکو|زکا", True),
        # Seen: qurbani -> "قرآن" (Quran) when the placeholder was lost.
        (r"\bqurbani\b|\budh?iyy?ah?\b", "qurbani", "قربانی", r"\bqurbani", r"قربانی", True),
        (r"\bhajj\b|\bpilgrimage\b", "Hajj", "حج", r"\bhaj+\b", r"حج", True),
        (r"\bramadh?an\b", "Ramzan", "رمضان", r"\bram(?:a|aa)?[zd]h?(?:a|aa)n\b", r"رمضان", True),
        # "pilgrimage to the Ka'ba" is often rendered as Hajj; accept it.
        (r"\bka.?a?ba\b", "Kaaba", "کعبہ", r"\bka.?a?ba|\bhaj+\b", r"کعب|حج", True),
        (r"\bsoul\b", "jaan", "جان", r"\bjaa?n\b|\bnafs\b|\binsaa?n", r"جان|نفس|انسان", False),
        (r"\bang(?:er|ry|rily)\b|\bwrath\b|\brage\b", "ghussa", "غصہ",
         r"\bgh?us+[aeo]", r"غص", False),
        # A negation must survive ("does not break" must not become "breaks").
        (r"\bnot\b|n't\b|\bnever\b|\bnone\b|\bnor\b|\bno\b", "nahi", "نہیں",
         r"\bnahi|\bnahin|\bna\b|\bnah\b|\bmat\b|\bkabhi\b|\bbaghair|\bbina\b|\bbe\b",
         r"نہیں|نہ|مت|کبھی|بغیر|بنا|بے|غیر|کوئی|نا", True),
        # Seen: "no God but Allah" -> "Allah ke siwa har koi barabar hai".
        (r"\bno (?:god|deity)\b|\bnone (?:has the right to be )?worshipp?ed\b|\bnone is worthy of worship\b",
         "koi mabood nahi", "کوئی معبود نہیں",
         r"\bma'?a?b(?:oo|u)d|\bilah\b|\bkhuda|\bibaa?dat|\bek hai|\bwahid",
         r"معبود|الہ|خدا|عبادت|ایک ہے|واحد", True),
        # "no God but Allah" must keep "but Allah" (seen: "koi mabood nahi" alone).
        (r"\bbut allah\b|\bexcept allah\b", "Allah ke siwa", "اللہ کے سوا",
         r"\bsiw?aa?y?e?\b|\bswaa?h?\b|\billa\b|\bmagar\b|\bsirf\b|\bbajuz\b|\bek hai|\bwahid",
         r"سوا|الا|مگر|صرف|بجز|ایک ہے|واحد", True),
        # Seen: "wish for his brother" -> "وہی دعا کرے" (pray, not wish).
        (r"\bwish(?:es|ed)? for\b", "pasand kare", "پسند کرے",
         r"\bpasand|\bchah(?!iy)|\btamann?a|\bkhwahish|\bkhuahish",
         r"پسند|چاہ(?!ی)|تمنا|خواہش", False),
        (r"\bpatien(?:ce|t)\b", "sabr", "صبر", r"\bsab(?:a)?r", r"صبر", False),
        (r"\bbrothers?\b", "bhai", "بھائی", r"\bbh?ai|\bbiradar|\bbhaiyon", r"بھائی|برادر", False),
        (r"\bhanafi\b", "Hanafi", "حنفی", r"\bhanafi\b", r"حنفی", True),
        (r"\bshafi.?i\b", "Shafi'i", "شافعی", r"\bshafi.?i\b", r"شافعی", True),
        (r"\bmaliki\b", "Maliki", "مالکی", r"\bmaliki\b", r"مالکی", True),
        (r"\bhanbali\b", "Hanbali", "حنبلی", r"\bhanbali\b", r"حنبلی", True),
        # Hints only: the right word is given, a synonym is not rejected.
        (r"\baccording to the \w+'?\w* school\b", "<name> madhhab ke mutabiq",
         "<name> مذہب کے مطابق", "", "", False),
        (r"\bforget\w*\b", "bhool kar", "بھول کر", "", "", False),
        (r"\binvalidat\w*|\bbreaks?\b", "toot jata hai",
         "ٹوٹ جاتا ہے", "", "", False),
        (r"\bworship\w*\b", "ibadat", "عبادت", "", "", False),
        (r"\bparents?\b", "walidain", "والدین", "", "", False),
        (r"\bsins?\b", "gunah", "گناہ", "", "", False),
        (r"\bnon-?muslims?\b", "ghair muslim", "غیر مسلم", "", "", False),
        (r"\breward\w*\b", "sawab", "ثواب", "", "", False),
        (r"\bmenstruat\w*|\bmenses\b|\bperiod\b", "haiz", "حیض", "", "", False),
        (r"\bpillars?\b", "arkan", "ارکان", "", "", False),
        (r"\bwitness\b", "gawahi", "گواہی", "", "", False),
        (r"\btestify\w*|\btestimony\b", "gawahi dena", "گواہی دینا", "", "", False),
        (r"\bquran\b|\bqur'an\b", "Quran", "قرآن", "", "", False),
        (r"\bstrong\w*\b", "taaqatwar", "طاقتور", "", "", False),
        (r"\bcontrols? himself\b|\bself-control\b", "khud par qaboo", "خود پر قابو", "", "", False),
        (r"\bcharity\b", "sadqa", "صدقہ", "", "", False),
        (r"\bmercy\b|\bmerciful\b", "rehmat", "رحمت", "", "", False),
        (r"\bfaith\b|\bbelie(?:f|ve)\b", "imaan", "ایمان", "", "", False),
        (r"\bhereafter\b", "aakhirat", "آخرت", "", "", False),
    )
    # Hindi or wrong words a Roman Urdu answer must never contain.
    TRANSLATION_BANNED_ROMAN = re.compile(
        r"\b(?:sthaan|sthan|pujan|puja|pooja|poojan|bhagwan|ishwar|dharm|dharam|"
        r"prarthana|upvas|upwas|paap|kshama|mandir|devta|shakti|sansar|jeevan|"
        r"vishwas|gyan|prem|mutarjim|ablaad)\b",
        re.I,
    )
    TRANSLATION_BANNED_URDU = re.compile(r"مترجم|پوجا|بھگوان")
    # Words a translation must not add when the English does not say them.
    TRANSLATION_INTRODUCED = (
        (r"\banimals?\b|\bbeasts?\b|\bcreatures?\b", r"\bjaa?nwar", r"جانور"),
        # Seen: "qurbani is wajib" -> "قرآن واجب ہے".
        (r"\bqur.?a?an\b|\bkoran\b|\bverse\b|\bayah?\b|\bsurah?\b", r"\bqur.?aa?n\b", r"قرآن"),
        (r"\bdisease|\bill(?:ness)?\b|\bsick", r"\bbeemar|\bbimar|\bmarz\b", r"بیمار|مرض"),
    )

    @classmethod
    def _translation_hints(cls, answer, language):
        urdu = language == "urdu"
        hints = []
        for english, roman, script, *_ in cls.TRANSLATION_TERMS:
            found = re.search(english, answer, re.I)
            if found:
                form = script if urdu else roman
                if "<name>" in form:
                    name = re.search(r"the (\S+) school", found.group(0), re.I)
                    name = name.group(1) if name else ""
                    if urdu:
                        name = {"hanafi": "حنفی", "maliki": "مالکی", "hanbali": "حنبلی"}.get(
                            name.casefold(), "شافعی" if name.casefold().startswith("shafi") else name)
                    form = form.replace("<name>", name)
                if form.casefold() == found.group(0).casefold():
                    continue
                hints.append(f'"{found.group(0)}" -> {form}')
        return list(dict.fromkeys(hints))

    @classmethod
    def _translation_terms_problem(cls, answer, translated, language):
        """Name the first meaning error found, or None."""
        urdu = language == "urdu"
        for english, roman, script, roman_ok, urdu_ok, required in cls.TRANSLATION_TERMS:
            found = re.search(english, answer, re.I) if required else None
            if not found:
                continue
            accepted = urdu_ok if urdu else roman_ok
            if not re.search(accepted, translated, 0 if urdu else re.I):
                return (
                    f"Translation dropped or changed '{script if urdu else roman}' "
                    f"(write '{script if urdu else roman}' for '{found.group(0)}')"
                )
        foreign = cls.FOREIGN_SCRIPT.search(translated)
        if foreign:
            return (
                f"Translation has letters of another script '{foreign.group(0)}' "
                "(use only Urdu words" + ("" if urdu else " in English letters") + ")"
            )
        if cls.HINT_LEAK.search(translated):
            return "Translation copied the word list"
        if not urdu:
            leftover = cls._english_leftover(answer, translated)
            if leftover:
                return f"Translation left an English word '{leftover}'"
        banned = cls.TRANSLATION_BANNED_URDU if urdu else cls.TRANSLATION_BANNED_ROMAN
        found = banned.search(translated)
        if found:
            return f"Translation used a wrong word '{found.group(0)}'"
        for english, roman, script in cls.TRANSLATION_INTRODUCED:
            if not re.search(english, answer, re.I) and re.search(
                script if urdu else roman, translated, 0 if urdu else re.I
            ):
                return "Translation added a word the English does not say"
        return None

    # Seen: "побачень" (Cyrillic) inside an Urdu answer.
    FOREIGN_SCRIPT = re.compile(
        r"[\u0370-\u03FF\u0400-\u052F\u0590-\u05FF\u0900-\u0DFF"
        r"\u0E00-\u0EFF\u1100-\u11FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]+"
    )
    # Seen: "Allah = Allah;", "Nabi ﷺ / Rasool" copied from the word list.
    HINT_LEAK = re.compile(r"\S\s*(?:=|->|→)\s*\S|ﷺ\s*/\s*\w")
    # English words a Roman Urdu answer may keep (Islamic terms, names).
    ROMAN_KEEP_WORDS = frozenset({
        "allah", "islam", "islamic", "muslim", "muslims", "quran", "hadith",
        "hadees", "sunnah", "sunnat", "zakat", "zakah", "hajj", "umrah",
        "ramadan", "ramzan", "kaaba", "wudu", "ghusl", "salah", "salat",
        "namaz", "imam", "fiqh", "fatwa", "madhhab", "hanafi", "maliki",
        "hanbali", "shafii", "wajib", "fard", "farz", "haram", "halal",
        "makruh", "sahih", "bukhari", "muslim", "jannah", "jahannam",
        "iman", "imaan", "taqwa", "sadaqah", "witr", "fajr", "zuhr", "asr",
        "maghrib", "isha", "jumuah", "qibla", "masjid", "dua", "shaitan",
        "tawaf", "ihram", "sharia", "shariah", "ummah", "sahabah", "nabi",
        "rasool", "ibadat", "qaza", "allah's",
        # English loanwords people type in Roman Urdu as they are.
        "calculator", "mobile", "computer", "internet", "online", "doctor",
        # Islamic terms written the same in English and Roman Urdu.
        "tayammum", "kaffara", "kaffarah", "iddat", "iddah", "talaq", "nikah",
        "sehri", "suhur", "iftar", "qasr", "haiz", "nifas", "tawbah", "taubah",
        "janazah", "istinja", "niyyat", "niyyah", "sajdah", "tashahhud", "takbir",
        "basmala", "bismillah", "adhan", "iqamah", "mahram", "khutbah", "jumma",
        # Seen: a correct "qurbani" rejected as an English leftover.
        "qurbani", "udhiya", "udhiyah", "nisab", "nisaab", "aqiqah", "aqiqa",
        "sadaqa", "sadqa", "fitrah", "fitra", "mehr", "mahr", "zakaat", "eid",
        "tarawih", "taraweeh", "tilawat", "itikaf", "aitkaf", "umra", "makrooh",
        # Seen: "crypto trading" rejected for the loanword "trading".
        "trading", "crypto", "cryptocurrency", "bitcoin", "forex", "shares",
        "stock", "bank", "insurance", "online", "business", "company",
    })
    ENGLISH_SUFFIX = re.compile(r"(?:tion|tions|sion|ness|ment|ments|ful|fully|ously|ous|ity|ities|ible|ably|edly|ingly)$")

    @classmethod
    def _english_leftover(cls, answer, translated):
        """An English word copied into Roman Urdu, e.g. "dutiful"."""
        english_words = set(re.findall(r"\b[a-z][a-z']*", answer))  # lowercase only: names are capitalised
        for word in re.findall(r"[A-Za-z']+", translated):
            key = word.casefold().strip("'")
            if len(key) < 5 or key in cls.ROMAN_KEEP_WORDS:
                continue
            if key in english_words and (
                key in cls.ENGLISH_FUNCTION_WORDS or len(key) >= 6
            ):
                return word
            # English word form even when the answer used another form
            # ("dutifully" in English, "dutiful" in the translation).
            if len(key) >= 6 and cls.ENGLISH_SUFFIX.search(key):
                return word
        return None

    TRANSLATION_FALLBACK_NOTE = {
        "roman_urdu": (
            "\n\n(Note: Is jawab ka durust Roman Urdu tarjuma nahi ho saka, "
            "is liye jawab English mein diya gaya hai.)"
        ),
        "urdu": (
            "\n\n(نوٹ: اس جواب کا درست اردو ترجمہ نہیں ہو سکا، اس لیے جواب "
            "انگریزی میں دیا گیا ہے۔)"
        ),
    }
    @classmethod
    def _translation_matches(cls, text, language):
        """Check that a translation is really in the requested language."""
        if language == "roman_urdu":
            if re.search(r"[\u0600-\u06FF]", text):
                return False
            if cls._detect_language(text) == "roman_urdu":
                return True
            # The question detector is strict on purpose. A short answer
            # such as "Witr namaz wajib hai." has few markers, so accept
            # it when it has an Urdu particle and little English grammar.
            words = re.findall(r"[a-z]+", text.casefold())
            if not words:
                return False
            english = sum(word in cls.ENGLISH_FUNCTION_WORDS for word in words)
            urdu = {"hai", "hain", "ka", "ki", "ke", "ko", "se", "mein", "ne",
                    "par", "aur", "ek", "nahi", "nahin", "bhi", "ya", "jo",
                    "yeh", "woh", "kar", "karna", "hota", "hoti", "tha", "thi"}
            return bool(set(words) & urdu) and english / len(words) < 0.15
        if language == "urdu":
            letters = re.findall(r"[A-Za-z\u0600-\u06FF]", text)
            urdu = re.findall(r"[\u0600-\u06FF]", text)
            return bool(letters) and len(urdu) / len(letters) >= 0.6
        return True

    # (English pattern, accepted Roman Urdu forms, accepted Urdu-script forms)
    LEGAL_TERM_RULES = (
        (r"\bwajib\b", r"\bw(?:a|aa)jib\b", r"واجب"),
        (r"\b(?:fard|farz)\b", r"\bfar[dz]\b", r"فرض"),
        (r"\bsunnah?\b", r"\bsunn(?:at|ah|a)\b", r"سنت"),
        (r"\bharam\b", r"\bh(?:a|aa)ram\b", r"حرام"),
        (r"\bhalal\b", r"\bh(?:a|aa)lal\b", r"حلال"),
        (r"\bmakruh\b", r"\bmakr(?:u|oo)h\b", r"مکروہ"),
        (r"\bmake[- ]?ups?\b|\bmade up\b|\bmaking up\b", r"\bqa[zd]a\b", r"قضا"),
    )
    # Terms a translation must not add when the English does not say them.
    LEGAL_TERM_INTRODUCTION = (
        # Seen (five pillars in Urdu): "offering prayers dutifully" ->
        # "فرض سے ... نماز"; a duty is a farz, so that is not an added ruling.
        (r"\b(?:fard|farz|obligatory|compulsory|mandatory|duty|duties|dutiful|dutifully)\b"
         r"|\b(?:personal|communal) obligations?\b",
         r"\bfar[dz]\b", r"فرض"),
        (r"\bharam\b|\bforbidden\b|\bprohibited\b|\bunlawful\b", r"\bh(?:a|aa)ram\b", r"حرام"),
        # Seen: "five obligatory prayers" -> "پانچ دعائیں واجب" (fard became wajib).
        (r"\bwajib\b|\bnecessary\b|\boperationally\b", r"\bw(?:a|aa)jib\b", r"واجب"),
    )

    @classmethod
    def _legal_terms_preserved(cls, answer, translated, language):
        """A translation must keep the ruling words and must not add new ones.

        Example caught: "witr is a sunna and not wajib" translated as
        "witr sunnat hai aur farz nahi" (wajib became farz).
        """
        urdu = language == "urdu"
        for english, roman, script in cls.LEGAL_TERM_RULES:
            if re.search(english, answer, re.I) and not re.search(
                script if urdu else roman, translated, 0 if urdu else re.I
            ):
                print(f"[LANGUAGE] Ruling term dropped: English {english} needs "
                      f"{script if urdu else roman}", flush=True)
                return False
        for english, roman, script in cls.LEGAL_TERM_INTRODUCTION:
            if not re.search(english, answer, re.I) and re.search(
                script if urdu else roman, translated, 0 if urdu else re.I
            ):
                print(f"[LANGUAGE] Ruling term added: {script if urdu else roman} "
                      f"but English has no {english}", flush=True)
                return False
        return True

    async def _translation_meaning_problem(self, answer, translated, language):
        """Ask the model whether the translation says what the English says.

        Catches a sentence left incomplete, e.g. "A Muslim should wish for
        his brother what he wishes for himself" translated as
        "ایک مسلمان اپنے بھائی کے لیے اپنے لیے چاہتا ہے". Any error in this
        check accepts the translation: it must never block an answer.
        """
        target = "Roman Urdu" if language == "roman_urdu" else "Urdu"
        messages = [
            {
                "role": "system",
                "content": (
                    f"You compare an English text with its {target} "
                    "translation. Reply with JSON only: "
                    '{"same_meaning": true or false, "problem": "short reason"}. '
                    "same_meaning is false only if the translation drops, adds "
                    "or changes a fact, a person, an action, an object, a "
                    "negation or a ruling, or leaves a sentence incomplete. "
                    "Different wording, word order or style is fine."
                ),
            },
            {
                "role": "user",
                "content": f"ENGLISH:\n{answer}\n\nTRANSLATION:\n{translated}",
            },
        ]
        start = time.perf_counter()
        try:
            raw = await ollama_client.generate(messages, task="verify")
        except Exception as error:
            print(f"[LANGUAGE] Meaning check failed: {error}", flush=True)
            return None
        raw = re.sub(r"<think>.*?</think>", "", str(raw), flags=re.S | re.I)
        print(
            f"[TIMING] Translation meaning check: {time.perf_counter() - start:.2f}s",
            flush=True,
        )
        found = re.search(r"\{.*\}", raw, re.S)
        try:
            result = json.loads(found.group(0)) if found else None
        except (ValueError, TypeError):
            result = None
        if not isinstance(result, dict) or result.get("same_meaning") is not False:
            return None
        reason = str(result.get("problem") or "meaning changed")[:200]
        return f"Meaning check failed: {reason}"

    # Urdu word -> Roman Urdu spelling, given to the transliteration step.
    # Seen errors: "ghabz" for غصے, "namāz" with accent marks.
    ROMAN_SPELLINGS = (
        ("نماز", "namaz"), ("روزہ", "roza"), ("روزے", "roze"), ("وضو", "wuzu"),
        ("زکوٰۃ", "zakat"), ("حج", "Hajj"), ("رمضان", "Ramzan"), ("کعبہ", "Kaaba"),
        ("اللہ", "Allah"), ("نبی ﷺ", "Nabi ﷺ"), ("رسول", "Rasool"), ("حنفی", "Hanafi"),
        ("غصہ", "ghussa"), ("غصے", "ghusse"), ("بھائی", "bhai"), ("طاقتور", "taaqatwar"),
        ("ارکان", "arkan"), ("گواہی", "gawahi"), ("عبادت", "ibadat"), ("گناہ", "gunah"),
        ("والدین", "walidain"), ("ثواب", "sawab"), ("صبر", "sabr"), ("ایمان", "imaan"),
        ("ہے", "hai"), ("ہیں", "hain"), ("نہیں", "nahi"), ("میں", "mein"),
        ("کے", "ke"), ("کی", "ki"), ("کا", "ka"), ("کو", "ko"), ("سے", "se"),
        ("اور", "aur"), ("چاہیے", "chahiye"), ("فرمایا", "farmaya"), ("کرنا", "karna"),
        ("دینا", "dena"), ("شامل", "shamil"), ("معبود", "mabood"), ("سوا", "siwa"),
        ("کوئی", "koi"), ("پسند", "pasand"), ("کرے", "kare"), ("رکھنا", "rakhna"),
        ("قائم", "qaim"), ("یہ", "yeh"), ("وہ", "woh"), ("جو", "jo"), ("پر", "par"),
        ("لیے", "liye"), ("ہو", "ho"), ("گا", "ga"), ("گی", "gi"), ("تھا", "tha"),
        ("ایک", "ek"), ("مسلمان", "musalman"), ("اسلام", "Islam"), ("پانچ", "paanch"),
        # Seen wrong: قابو -> "qabool", حقیقی طور -> "true tor",
        # مندرجہ ذیل -> "inha dilwala", اس بات -> "as bati".
        ("قابو", "qaboo"), ("حقیقی", "haqeeqi"), ("طور", "taur"), ("مندرجہ", "mundarja"),
        ("ذیل", "zail"), ("اس", "is"), ("بات", "baat"), ("مطابق", "mutabiq"),
        ("کریم", "Kareem"), ("ستون", "sutoon"), ("رہے", "rahe"), ("رہی", "rahi"),
        ("ادا", "ada"), ("کرتے", "karte"), ("مسلک", "maslak"), ("غسل", "ghusl"),
        ("طریقہ", "tareeqa"), ("کالعدم", "kalaadam"), ("نیند", "neend"), ("قرار", "qarar"),
        ("دیتی", "deti"), ("دیتا", "deta"), ("سنت", "sunnat"), ("واجب", "wajib"),
        ("فرض", "farz"), ("قضا", "qaza"), ("شافعی", "Shafi'i"), ("وتر", "witr"),
        ("ضروری", "zaroori"), ("درست", "durust"), ("جائز", "jaiz"), ("رسمی", "rasmi"),
        ("ہاتھ", "haath"), ("کلائی", "kalai"), ("مکمل", "mukammal"), ("بھول", "bhool"),
        ("کھانا", "khana"), ("پینا", "peena"), ("ٹوٹتا", "tootta"), ("نبی", "Nabi"), ("غیر", "ghair"),
        ("حالت", "haalat"), ("گہری", "gehri"), ("جسم", "jism"), ("ہوا", "hawa"),
        ("تیمم", "tayammum"), ("رکعت", "rakat"), ("عشاء", "Isha"), ("فجر", "Fajr"),
        ("قرآن", "Quran"), ("حدیث", "hadees"), ("ثابت", "saabit"), ("حکم", "hukm"),
        # Seen wrong: بازو -> "baso", مسح -> "masch", ہیں -> "hiin".
        ("بازو", "bazu"), ("بازوؤں", "bazuon"), ("مسح", "masah"), ("چہرہ", "chehra"),
        ("چہرے", "chehre"), ("کہنیوں", "kohniyon"), ("ٹخنوں", "takhnon"), ("پاؤں", "paon"),
        ("پیروں", "pairon"), ("دھوئیں", "dhoyen"), ("دھونا", "dhona"), ("چوتھائی", "chothai"),
        ("حصہ", "hissa"), ("سر", "sar"), ("الہی", "ilahi"), ("لازمی", "lazmi"),
        ("فرائض", "faraiz"), ("والو", "walo"), ("پڑھنا", "parhna"), ("چاہتے", "chahte"),
        # Seen wrong: بہتر -> "better", بالکل -> "balkal", محسوس -> "musukh",
        # رخصت -> "ruxsat".
        ("بہتر", "behtar"), ("بالکل", "bilkul"), ("محسوس", "mehsoos"), ("رخصت", "rukhsat"),
        ("مسافر", "musafir"), ("سفر", "safar"), ("ممکن", "mumkin"), ("دوران", "dauran"),
        ("قصوروار", "qusoorwar"), ("رحمت", "rehmat"), ("استعمال", "istemal"),
        ("ضرورت", "zaroorat"), ("آیت", "ayat"), ("چھوڑ", "chhor"),
        # Seen wrong: مقدار -> "mquantity", تازہ ترین -> "tazahatrain".
        ("مقدار", "miqdar"), ("تازہ", "taaza"), ("ترین", "tareen"), ("معلومات", "maloomat"),
        ("حوالہ", "hawala"), ("تفصیلات", "tafseelat"), ("بارے", "baare"),
        ("تیمم", "tayammum"), ("نیت", "niyyat"), ("توبہ", "tauba"), ("کفارہ", "kaffara"),
        ("نجاست", "najasat"), ("زمین", "zameen"), ("اجازت", "ijazat"), ("فاصلے", "faasle"),
        # Seen wrong: دائیں -> "Daimi", کہنی -> "khanee", ختم -> "khata".
        ("دائیں", "daayen"), ("بائیں", "baayen"), ("کہنی", "kohni"), ("ختم", "khatam"),
        ("بہانے", "bahane"), ("پتھر", "pathar"), ("مساوی", "masawi"),
        ("بسم اللہ", "Bismillah"), ("ناپاکی", "napaki"), ("ہاتھ", "haath"), ("ماریں", "maarein"),
        # Seen wrong: معمول -> "mcmool", اخراج -> "axrija", خوشی -> "khushiy".
        ("معمول", "mamool"), ("اخراج", "ikhraaj"), ("لذت", "lazzat"), ("احتلام", "ehtelam"),
        ("منی", "mani"), ("جنسی", "jinsi"), ("وجہ", "wajah"), ("جگہ", "jagah"),
        ("عالم", "aalim"), ("اہلِ", "ahl-e"), ("ذکر", "zikr"), ("شریعت", "shariat"),
        ("تجارت", "tijarat"), ("مالیاتی", "maaliyati"), ("آلات", "aalaat"), ("قانون", "qanoon"),
        ("مقامی", "muqami"), ("پابندی", "pabandi"), ("معاشرے", "muashre"), ("معاملات", "muamlat"),
        # Seen wrong (crypto answer): ممنوع -> "mominu" (believer), مخصوص -> "mukhtasar",
        # طور پر -> "tar aur", تعین -> "tayyab", عالمگیر -> "aalimgar".
        ("ممنوع", "mamnoo"), ("مجموعی", "majmooi"),
        # Seen wrong (wudu answer): خلل -> "khilaf", مطالبہ -> "matlaab", حوصلہ افزائی -> "huslafazai".
        ("نبوی", "nabawi"), ("رکاوٹ", "rukawat"), ("رکاوٹیں", "rukawaten"), ("رکاوٹوں", "rukawaton"),
        ("انجام", "anjam"), ("مختصر", "mukhtasar"), ("تسلسل", "tasalsul"), ("خلل", "khalal"),
        ("ڈالتی", "dalti"), ("ڈالتا", "dalta"), ("دوبارہ", "dobara"), ("شروع", "shuru"),
        ("مطالبہ", "mutalba"), ("بچنا", "bachna"), ("درستگی", "durustagi"), ("متاثر", "mutasir"),
        ("طویل", "taweel"), ("حوصلہ افزائی", "hausla afzai"), ("اپنا", "apna"), ("اپنے", "apne"),
        ("مخصوص", "makhsoos"), ("تعین", "taayyun"), ("عالمگیر", "aalamgeer"),
        ("جزوی", "juzwi"), ("متنوع", "mutanawwe"), ("نوعیت", "nauiyat"), ("تعمیل", "taameel"),
        # Glossary words from the IndicTrans2 fiqh glossary.
        ("جوف", "jauf"), ("فدیہ", "fidya"), ("نصاب", "nisab"), ("عمرہ", "Umrah"), ("نذر", "nazr"),
        ("ناجائز", "najaiz"), ("حرام", "haram"), ("حلال", "halal"), ("مکروہ", "makrooh"),
        ("تحریمی", "tahreemi"), ("تنزیہی", "tanzeehi"), ("مستحب", "mustahab"), ("سنتِ", "sunnat-e"),
        ("مؤکدہ", "muakkada"), ("محرم", "mahram"), ("مہر", "mehr"), ("عدت", "iddat"),
        ("طلاق", "talaq"), ("طلاقِ", "talaq-e"), ("رجعی", "rajee"), ("بائن", "bain"),
        ("کافر", "kafir"), ("شرک", "shirk"), ("غیبت", "gheebat"), ("بدعت", "bidat"),
        ("فقہاء", "fuqaha"), ("شرعی", "shari"), ("اصول", "usool"), ("اجماع", "ijma"),
        ("قیاس", "qiyas"), ("صحیح", "sahih"), ("سجدۂ", "sajda-e"), ("سہو", "sahw"),
        ("جنابت", "janabat"), ("پاک", "paak"), ("نفاس", "nifas"), ("استحاضہ", "istihaza"),
        ("مذی", "mazi"), ("موزے", "moze"), ("ستر", "satar"), ("اذان", "azan"),
        ("فرضِ", "farz-e"), ("عین", "ain"), ("کفایہ", "kifaya"), ("باطل", "batil"), ("لازم", "lazim"),
        # Seen wrong (kaffara answer): ساٹھ -> "saatthe", لگاتار -> "lagatara",
        # مشتمل -> "mashamil", اکثریت -> "akthariyat", بدقسمت -> "badqasamt".
        ("ساٹھ", "saath"), ("لگاتار", "lagatar"), ("مشتمل", "mushtamil"), ("اکثریت", "aksariyat"),
        ("نظریہ", "nazariya"), ("مسکین", "miskeen"), ("مسکینوں", "miskeenon"), ("غلام", "ghulam"),
        ("آزاد", "azad"), ("ناممکن", "namumkin"), ("مہینوں", "mahinon"), ("ماہ", "maah"),
        ("کھلانا", "khilana"), ("توڑنے", "torne"), ("توڑنا", "torna"), ("ظہار", "zihar"),
        ("پسماندہ", "pasmanda"), ("افراد", "afraad"), ("نیند", "neend"),
        ("نمازِ", "namaz-e"), ("جنازہ", "janaza"), ("جنازے", "janaze"), ("خطبہ", "khutba"),
        ("خطبے", "khutbe"), ("باجماعت", "ba-jamaat"), ("حدث", "hadas"),
        ("محرّم", "Muharram"), ("ولی", "wali"), ("وسوسے", "waswase"), ("وسوسہ", "waswasa"), ("ضعیف", "zaeef"),
        ("مشورہ", "mashwara"), ("ماہر", "maahir"), ("حمایت", "himayat"), ("فائدہ", "faida"),
        ("ذریعہ", "zariya"), ("ذریعے", "zariye"), ("عام", "aam"), ("کیونکہ", "kyunke"),
        ("ٹریڈنگ", "trading"), ("کریپٹوکرنسی", "cryptocurrency"), ("کرپٹو", "crypto"),
        ("اسلامی", "Islami"), ("فرماتا", "farmata"), ("پوچھ", "poochh"), ("لو", "lo"),
        ("جانتے", "jante"), ("اگر", "agar"), ("آپ", "aap"), ("تو", "to"), ("کوئی", "koi"),
        ("کسی", "kisi"), ("کر", "kar"), ("کیا", "kiya"), ("جا", "ja"), ("سکتا", "sakta"),
        ("سکتی", "sakti"), ("ان", "in"), ("نہ", "na"), ("بھی", "bhi"), ("ہوتا", "hota"),
        ("ہوتی", "hoti"), ("ہوگی", "hogi"), ("ہوگا", "hoga"), ("کرتا", "karta"), ("کرتی", "karti"),
        ("جس", "jis"), ("ہر", "har"), ("ایسے", "aise"), ("ایسی", "aisi"), ("پاس", "paas"),
        ("فوری", "fori"), ("سے", "se"), ("زیادہ", "zyada"), ("کم", "kam"), ("پورا", "poora"),
        ("رکھنے", "rakhne"), ("کہ", "ke"), ("لیکن", "lekin"), ("ساتھ", "saath"), ("مشترکہ", "mushtarka"), ("مسلک", "maslak"), ("مذہب", "mazhab"),
        # Common words, so the fixed spelling is used instead of the model's.
        ("یا", "ya"), ("جیسے", "jaise"), ("جیسا", "jaisa"), ("چیز", "cheez"),
        ("چیزیں", "cheezen"), ("دیکھنا", "dekhna"), ("سمجھا", "samjha"), ("سمجھی", "samjhi"),
        ("جاتا", "jata"), ("جاتی", "jati"), ("جاتے", "jate"), ("آنکھیں", "aankhen"),
        ("کپڑوں", "kapdon"), ("کپڑے", "kapde"), ("پریشان", "pareshan"), ("کن", "kun"),
        ("تھے", "the"), ("تھی", "thi"), ("گے", "ge"), ("ہم", "hum"), ("انہیں", "unhein"),
        ("اپنے", "apne"), ("اپنی", "apni"), ("اپنا", "apna"), ("بعد", "baad"),
        ("پہلے", "pehle"), ("بغیر", "baghair"), ("صرف", "sirf"), ("بہت", "bohat"),
        ("کچھ", "kuch"), ("سب", "sab"), ("دو", "do"), ("تین", "teen"), ("چار", "chaar"),
        ("پہلی", "pehli"), ("دوسری", "doosri"), ("دوسرے", "doosre"), ("وقت", "waqt"),
        ("دن", "din"), ("رات", "raat"), ("حرکت", "harkat"), ("حرکتیں", "harkaten"),
        ("عمل", "amal"), ("اعمال", "aamaal"), ("لوگ", "log"), ("لوگوں", "logon"),
        ("بچوں", "bachon"), ("عورت", "aurat"), ("مرد", "mard"), ("شوہر", "shohar"),
        ("بیوی", "biwi"), ("پانی", "pani"), ("ناجائز", "najaiz"), ("حرام", "haram"),
        ("حلال", "halal"), ("صحیح", "sahih"), ("غلط", "ghalat"), ("لازم", "lazim"),
        ("شرط", "shart"), ("مطلب", "matlab"), ("یعنی", "yani"), ("سکتے", "sakte"),
        ("دیا", "diya"), ("دی", "di"), ("دیں", "dein"), ("کریں", "karein"), ("کرنے", "karne"),
        ("ہونے", "hone"), ("ہوں", "hon"), ("رہا", "raha"), ("گیا", "gaya"), ("گئی", "gayi"),
        ("گئے", "gaye"), ("والا", "wala"), ("والی", "wali"), ("والے", "wale"),
        ("مسلسل", "musalsal"), ("الگ", "alag"), ("نیچے", "neeche"), ("اوپر", "upar"),
        ("حصوں", "hisson"), ("حصے", "hisse"), ("اگرچہ", "agarche"), ("بشرطیکہ", "basharte ke"),
        ("تاکہ", "taake"), ("کیوں", "kyun"), ("کب", "kab"), ("کہاں", "kahan"),
        ("کیسے", "kaise"), ("احادیث", "ahadees"), ("روایت", "riwayat"), ("صحابہ", "sahaba"),
        ("مسجد", "masjid"), ("امام", "imam"), ("جماعت", "jamaat"), ("رکوع", "ruku"),
        ("سجدہ", "sajda"), ("سجدے", "sajde"), ("قیام", "qiyam"), ("سلام", "salam"),
        ("دعا", "dua"), ("پیشاب", "peshab"), ("خون", "khoon"), ("نکلنا", "nikalna"),
        ("ٹوٹ", "toot"), ("ٹوٹ جاتا", "toot jata"), ("جائے", "jaye"), ("جاتا ہے", "jata hai"),
        ("کرے", "kare"), ("رکھنا", "rakhna"), ("ہوئے", "hue"), ("ہوئی", "hui"), ("اسے", "use"),
        ("اس کے", "us ke"), ("اس کی", "us ki"), ("ان کے", "un ke"), ("ان کی", "un ki"),
        ("ان کا", "un ka"), ("اس کا", "us ka"), ("انتہائی", "intehai"),
        ("نامناسب", "namunasib"), ("چھلانگ", "chhalang"), ("لگانا", "lagana"),
        ("منسلک", "munsalik"), ("پچھلے", "pichhle"), ("حالانکہ", "halanke"),
        ("البتہ", "albatta"), ("ضرور", "zaroor"), ("بار", "baar"), ("مرتبہ", "martaba"),
        ("علماء", "ulama"), ("فقہاء", "fuqaha"), ("مسائل", "masail"), ("مسئلہ", "masla"),
        ("جواب", "jawab"), ("سوال", "sawal"),
        # Seen wrong: مطابق -> "matobq", اخراجات -> "axrojat", قربانی -> "qurbania".
        ("قربانی", "qurbani"), ("نصاب", "nisab"), ("عاقل", "aqil"), ("بالغ", "baligh"),
        ("مقیم", "muqeem"), ("اخراجات", "akhrajat"), ("زائد", "zaid"), ("شرائط", "sharait"),
        ("شخص", "shakhs"), ("دولت", "daulat"), ("مال", "maal"), ("قسم", "qism"),
        ("مکروہ", "makrooh"), ("باطل", "baatil"), ("دھیانی", "dhiyani"), ("قدم", "qadam"),
        ("ہتھیلی", "hatheli"), ("ہتھیلیوں", "hatheliyon"), ("انگلیوں", "ungliyon"), ("انگلیاں", "ungliyan"), ("اندرونی", "androoni"), ("سطح", "satah"), ("انسان", "insaan"), ("نجی", "niji"), ("چھونا", "chhoona"), ("چھونے", "chhoone"), ("چھوا", "chhua"), ("باہر", "bahar"), ("چاہے", "chahe"), ("مادہ", "madda"), ("سوائے", "siwaye"), ("محرم", "mehram"), ("درمیان", "darmiyan"), ("جلد", "jild"), ("رابطہ", "raabta"), ("بوڑھے", "boorhe"), ("بوڑھی", "boorhi"), ("مخالف", "mukhalif"), ("جنس", "jins"), ("لاش", "laash"), ("برقرار", "barqarar"), ("رہتا", "rehta"), ("رہتی", "rehti"), ("عوامل", "awamil"), ("ملے", "mile"), ("جانتا", "janta"), ("شرمگاہ", "sharmgah"), ("براہِ راست", "barah-e-raast"), ("براہ راست", "barah-e-raast"), ("عورتوں", "auraton"), ("بچے", "bachche"), ("بچی", "bachchi"), ("بے ہوشی", "be-hoshi"), ("پاخانہ", "pakhana"), ("خارج", "kharij"), ("نکلے", "nikle"), ("پیٹھ", "peeth"), ("ٹیک", "teek"), ("لگا", "laga"), ("سونا", "sona"), ("اونگھ", "oongh"), ("ہوش", "hosh"), ("عقل", "aql"), ("زائل", "zail"), ("مالکی", "Maliki"), ("حنبلی", "Hanbali"), ("اجنبی", "ajnabi"),
        ("جب", "jab"), ("تک", "tak"), ("تب", "tab"), ("پہ", "pe"), ("جن", "jin"), ("مگر", "magar"), ("بلکہ", "balke"), ("چونکہ", "chunke"), ("لہٰذا", "lihaza"), ("لہذا", "lihaza"), ("اسی", "isi"), ("انہی", "unhi"), ("یہی", "yahi"), ("وہی", "wahi"), ("ویسے", "waise"), ("ایسا", "aisa"), ("کون", "kaun"), ("کتنا", "kitna"), ("کتنی", "kitni"), ("کتنے", "kitne"), ("دیتے", "dete"), ("دے", "de"), ("ہوتے", "hote"), ("ہونا", "hona"), ("جائیں", "jayen"), ("جانا", "jana"), ("جانے", "jane"), ("رہتے", "rehte"), ("چاہئے", "chahiye"), ("مل", "mil"), ("ملتا", "milta"), ("ملنا", "milna"), ("لئے", "liye"), ("علاوہ", "alawa"), ("طرف", "taraf"), ("صورت", "soorat"), ("حال", "haal"), ("سال", "saal"), ("چیزوں", "chizon"), ("آدمی", "aadmi"), ("بچہ", "bachcha"), ("تھوڑا", "thora"), ("بس", "bas"), ("پھر", "phir"), ("اب", "ab"), ("ابھی", "abhi"), ("یہاں", "yahan"), ("وہاں", "wahan"), ("تم", "tum"), ("انہوں نے", "unhon ne"), ("انہوں", "unhon"), ("نے", "ne"), ("خواہ", "khwah"), ("نکلتا", "nikalta"), ("آتا", "aata"), ("آتی", "aati"), ("آنا", "aana"), ("لینا", "lena"), ("لیتا", "leta"), ("پڑھے", "parhe"), ("پڑھنی", "parhni"), ("مستحب", "mustahab"), ("ٹوٹنا", "tootna"), ("احکام", "ahkam"), ("دلیل", "daleel"), ("صلی اللہ علیہ وسلم", "sallallahu alaihi wasallam"), ("علیہ", "alaih"), ("جانتی", "janti"), ("خیال", "khayal"), ("رائے", "raaye"), ("قول", "qaul"), ("اختلاف", "ikhtilaf"), ("اتفاق", "ittifaq"), ("اہم", "aham"), ("مزید", "mazeed"), ("مثلاً", "maslan"), ("مثال", "misaal"), ("خاص", "khaas"), ("کیلئے", "ke liye"), ("کےلیے", "ke liye"), ("پوری", "poori"), ("پورے", "poore"), ("آدھا", "aadha"), ("ویسی", "waisi"), ("دوسرا", "doosra"), ("پہلا", "pehla"), ("آخری", "aakhri"), ("آخر", "aakhir"), ("منہ", "munh"), ("ناک", "naak"), ("کان", "kaan"), ("جماع", "jima"), ("پاک", "paak"), ("ناپاک", "napaak"), ("طہارت", "taharat"),
        # Seen wrong in the Roman Urdu evals: سلوک -> "slok", حقدار -> "hikdar",
        # ماں -> "maan", بیان -> "biaan", ظاہر -> "zahar", متعلق -> "muataal",
        # برعکس -> "berakos", محض -> "maaj", اقتباس -> "iqtaab".
        ("سلوک", "sulook"), ("اچھا", "achha"), ("اچھے", "achhe"), ("اچھی", "achhi"),
        ("حقدار", "haqdar"), ("ماں", "maa"), ("باپ", "baap"), ("والدین", "walidain"),
        ("بیان", "bayan"), ("ظاہر", "zahir"), ("زور", "zor"), ("کریم", "Kareem"),
        ("غصہ", "ghussa"), ("غصے", "ghusse"), ("آنے", "aane"), ("اقتباس", "iqtibas"),
        ("ہدایت", "hidayat"), ("اعادہ", "iaada"), ("مانگا", "manga"), ("متعلق", "mutalliq"),
        ("حکم", "hukm"), ("انعام", "inaam"), ("انعامات", "inamaat"), ("سچ", "sach"),
        ("بولنا", "bolna"), ("راستی", "rasti"), ("لے", "le"), ("جنت", "jannat"),
        ("برعکس", "bar-aks"), ("توڑتا", "torta"), ("توڑتی", "torti"), ("ٹیسٹ", "test"),
        ("مانتا", "manta"), ("محض", "mehz"), ("نکالنا", "nikalna"), ("قابل", "qabil"),
        ("کمزور", "kamzor"), ("داخل", "dakhil"), ("عملی", "amali"), ("ناخن", "nakhun"),
        ("بڑھانا", "barhana"), ("بڑھانے", "barhane"), ("شریک", "shareek"), ("حیات", "hayat"),
        ("خوبصورتی", "khubsoorati"), ("قبول", "qubool"), ("شکل", "shakal"), ("صفائی", "safai"),
        ("محتاط", "mohtat"), ("رہنا", "rehna"), ("باقاعدگی", "baqaidagi"), ("کاٹنا", "kaatna"),
        ("کاٹنے", "kaatne"), ("چاہیے", "chahiye"), ("ایک", "ek"),
        # Model spellings seen in the second run: سمجھتا -> "smjhata",
        # انجکشن -> "anjikshun", گریز -> "giriz", غذائیت -> "ghazaiyat".
        ("سمجھتا", "samajhta"), ("سمجھتی", "samajhti"), ("سمجھتے", "samajhte"),
        ("انجکشن", "injection"), ("ٹپکیاں", "tapkiyan"), ("غذائیت", "ghizaiyat"),
        ("گریز", "gurez"), ("معقول", "maqool"), ("لمبا", "lamba"), ("لمبے", "lambe"),
        ("تراشنے", "tarashne"), ("جہاں", "jahan"), ("قدر", "qadr"),
    )

    URDU_WORD = re.compile(r"[\u0600-\u06FF\u0750-\u077F]+")

    # Letter by letter, used only for a stray one- or two-letter piece of
    # Urdu script the model left (seen: a lone "ز" threw away a whole answer).
    URDU_LETTERS = {
        "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s",
        "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z",
        "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
        "ض": "z", "ط": "t", "ظ": "z", "ع": "", "غ": "gh", "ف": "f", "ق": "q",
        "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o",
        "ہ": "h", "ھ": "h", "ء": "", "ی": "i", "ے": "e", "ئ": "", "ۃ": "t",
    }

    URDU_PUNCTUATION = {"،": ",", "۔": ".", "؟": "?", "؛": ";", "٪": "%"}

    @classmethod
    def _preswap_roman(cls, urdu_text):
        """Write every known Urdu word with its fixed Roman spelling (longest
        first), so the model only spells words it has no spelling for. Seen:
        the model ignored the spelling list ("mominu" for ممنوع)."""
        known = dict(cls.ROMAN_SPELLINGS)
        pattern = re.compile(
            r"(?<![\u0600-\u06FF])(?:"
            + "|".join(re.escape(word) for word in sorted(known, key=len, reverse=True))
            + r")(?![\u0600-\u06FF])"
        )
        # Punctuation first: "،" and "۔" are in the Urdu block and would
        # otherwise stop the word before them from matching.
        text = urdu_text
        for mark, latin in cls.URDU_PUNCTUATION.items():
            text = text.replace(mark, latin)
        return pattern.sub(lambda match: known[match.group(0)], text)

    async def _transliterate_to_roman(self, urdu_text, problem=None):
        """Urdu script -> Roman Urdu, letters only: the meaning was already
        fixed (and checked) in the Urdu translation step."""
        swapped = self._preswap_roman(urdu_text)
        if not re.search(r"[\u0600-\u06FF\u0750-\u077F]", swapped):
            print("[LANGUAGE] Transliteration: all words known, model skipped", flush=True)
            return self._capitalise_sentences(self._strip_accents(swapped))
        print(f"[LANGUAGE] Transliteration pre-swap: {self._preview(swapped, 300)}", flush=True)
        # Only the Urdu-script words left after the swap go to the model, as
        # a word list. Seen when the whole text was sent: the model changed
        # words already in English letters (walidain -> walidan, ghusse ->
        # ghusle) and left one letter in Urdu script, which threw away the
        # whole translation.
        words = list(dict.fromkeys(self.URDU_WORD.findall(swapped)))
        system = (
            "You write Urdu words in Roman Urdu: plain English letters (a-z), "
            "as people in Pakistan type them on WhatsApp, with no accent marks "
            "(write namaz, not nam\u0101z). Do not translate a word into English. "
            "Use the sentence only to tell which word is meant. Return JSON "
            "only: an object whose keys are the given Urdu words, exactly as "
            "given, and whose values are their Roman Urdu spellings."
        )
        if problem:
            system += f" Your previous answer was rejected: {problem}. Fix that."
        user = (
            f"Sentence: {swapped}\n\n"
            "Words:\n" + "\n".join(words)
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            raw = await ollama_client.generate(
                messages, json_mode=True, task="answer",
                model=settings.TRANSLATION_MODEL or None,
            )
        except Exception as error:
            print(f"[LANGUAGE] Transliteration failed: {error}", flush=True)
            if not settings.TRANSLATION_MODEL:
                return None
            # e.g. TRANSLATION_MODEL is not installed: use the main model.
            try:
                raw = await ollama_client.generate(messages, json_mode=True, task="answer")
            except Exception as error:
                print(f"[LANGUAGE] Transliteration failed: {error}", flush=True)
                return None
        try:
            spelled = self._parse_json(raw)
        except Exception:
            spelled = {}
        spellings = {}
        if isinstance(spelled, dict):
            for urdu, roman in spelled.items():
                roman = self._strip_accents(str(roman or "")).strip()
                # One or two Latin words; anything else is not a spelling.
                if urdu in words and re.fullmatch(r"[A-Za-z'\-]+(?: [A-Za-z'\-]+)?", roman):
                    spellings[urdu] = roman.lower()
        print(f"[LANGUAGE] Model spellings: {spellings}", flush=True)
        roman = self.URDU_WORD.sub(lambda m: spellings.get(m.group(0), m.group(0)), swapped)
        return self._capitalise_sentences(self._strip_accents(roman))

    @staticmethod
    def _capitalise_sentences(text):
        """"... hai. agar ..." -> "... hai. Agar ..." """
        return re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)

    # "صلی اللہ علیہ وسلم" (also with Arabic letters ى/ه) -> ﷺ, so the
    # Roman Urdu step keeps the salutation instead of leaving Urdu script.
    _SAW = r"صل[یىي]\s*ال?ل[ہهّٰ]+\s*عل[یيى][ہه]\s*و\s*سلم"
    SALUTATION = re.compile(r"\(\s*" + _SAW + r"\s*\)|" + _SAW)

    @classmethod
    def _finish_roman(cls, roman):
        """Replace Urdu-script words left in a Roman Urdu text (seen: "zakaat
        دینا ... شامل hain") with known spellings; return (text, unknown)."""
        roman = cls.SALUTATION.sub("ﷺ", roman)
        known = dict(cls.ROMAN_SPELLINGS)
        unknown = []
        def swap(match):
            word = match.group(0)
            if word in known:
                return known[word]
            if len(word) <= 2 and all(ch in cls.URDU_LETTERS for ch in word):
                return "".join(cls.URDU_LETTERS[ch] for ch in word)
            unknown.append(word)
            return word
        text = re.sub(r"[\u0600-\u06FF\u0750-\u077F]+", swap, roman)
        return text, list(dict.fromkeys(unknown))

    def _roman_problem(self, answer, roman):
        if not self._translation_matches(roman, "roman_urdu"):
            return "Transliteration is not roman_urdu"
        if not self._legal_terms_preserved(answer, roman, "roman_urdu"):
            return "Transliteration changed or dropped a ruling term"
        return self._translation_terms_problem(answer, roman, "roman_urdu")

    def _back_translation_score(self, answer, back):
        """CrossEncoder score of (English answer, Urdu translated back)."""
        load = getattr(rag_reranker, "_load_model", None)
        if load is None:
            return None
        try:
            return float(load().predict([(answer, back)])[0])
        except Exception as error:
            print(f"[INDICTRANS] Back-translation score failed: {error}", flush=True)
            return None

    async def _indictrans_urdu(self, answer):
        """English -> Urdu with IndicTrans2, checked; None when rejected."""
        from app.translation import indictrans

        start = time.perf_counter()
        try:
            urdu = await asyncio.to_thread(indictrans.to_urdu, answer)
        except Exception as error:
            print(f"[INDICTRANS] Translation failed: {error}", flush=True)
            return None
        urdu = self._dedupe_sentences(urdu)
        print(
            f"[INDICTRANS] Urdu ({time.perf_counter() - start:.2f}s): "
            f"{self._preview(urdu, 300)}",
            flush=True,
        )
        if not self._translation_matches(urdu, "urdu"):
            problem = "Translation is not urdu"
        elif not self._legal_terms_preserved(answer, urdu, "urdu"):
            problem = "Translation changed or dropped a ruling term"
        else:
            problem = self._translation_terms_problem(answer, urdu, "urdu")
        if not problem:
            try:
                back = await asyncio.to_thread(indictrans.to_english, urdu)
            except Exception as error:
                back = None
                print(f"[INDICTRANS] Back-translation failed: {error}", flush=True)
            if back:
                score = self._back_translation_score(answer, back)
                print(
                    f"[INDICTRANS] Back-translation (score={score}): "
                    f"{self._preview(back, 300)}",
                    flush=True,
                )
                if score is not None and score < settings.INDICTRANS_MIN_SCORE:
                    problem = (
                        f"Back-translation score {score:.3f} below "
                        f"{settings.INDICTRANS_MIN_SCORE}"
                    )
        if problem:
            print(f"[INDICTRANS] Rejected: {problem}", flush=True)
            # Full text, so the wrong word can be found (the preview above is cut).
            print(f"[INDICTRANS] Rejected Urdu (full): {urdu}", flush=True)
            return None
        return urdu

    async def _roman_from_urdu(self, answer, urdu):
        """Urdu script -> Roman Urdu letters (checked, one retry); None if rejected."""
        print(f"[LANGUAGE] Urdu step accepted: {self._preview(urdu, 300)}", flush=True)
        urdu = self.SALUTATION.sub("ﷺ", urdu)
        problem = None
        for attempt in (1, 2):
            roman = await self._transliterate_to_roman(urdu, problem)
            if not roman:
                break
            roman, unknown = self._finish_roman(self._dedupe_sentences(roman))
            if unknown:
                problem = (
                    "these words are still in Urdu script, write them in "
                    "English letters: " + ", ".join(unknown)
                )
            else:
                problem = self._roman_problem(answer, roman)
            if not problem:
                print("[LANGUAGE] Roman Urdu via Urdu script: accepted", flush=True)
                return roman
            print(
                f"[LANGUAGE] Transliteration attempt {attempt}: {problem}: "
                f"{self._preview(roman, 300)}",
                flush=True,
            )
        print("[LANGUAGE] Transliteration rejected; keeping verified English", flush=True)
        return None

    async def _translate_verified_answer(self, answer, language, fallback=True):
        """Translate; with fallback=False return None instead of English.

        URDU_TRANSLATOR=indictrans2: English -> Urdu with IndicTrans2
        (checked, plus a back-translation check); Roman Urdu = that Urdu in
        Roman letters. Any rejection shows the verified English answer.

        Otherwise, Roman Urdu with ROMAN_URDU_VIA_URDU: English -> Urdu
        (chat model, checked) -> Roman letters (checked, one retry). The
        direct English -> Roman Urdu route is used only when the Urdu
        translation itself failed.
        """
        english = answer + self.TRANSLATION_FALLBACK_NOTE.get(language, "") if fallback else None
        if language in ("urdu", "roman_urdu") and settings.URDU_TRANSLATOR == "indictrans2":
            urdu = await self._indictrans_urdu(answer)
            if not urdu:
                return english
            if language == "urdu":
                return urdu
            return await self._roman_from_urdu(answer, urdu) or english
        if language == "roman_urdu" and settings.ROMAN_URDU_VIA_URDU:
            urdu = await self._translate_verified_answer_once(answer, "urdu", fallback=False)
            if not urdu:
                print("[LANGUAGE] Urdu-script route failed; translating directly", flush=True)
                return await self._translate_verified_answer_once(answer, language, fallback)
            return await self._roman_from_urdu(answer, urdu) or english
        return await self._translate_verified_answer_once(answer, language, fallback)

    async def _translate_verified_answer_once(self, answer, language, fallback=True):
        """Translate only after evidence checks; never translate citations.

        The output language is checked. If the model returns English (or
        the wrong script), one stricter attempt is made; if that fails too,
        the verified English answer is kept and the fallback is logged.
        """
        if language == "english":
            return answer
        target = "Roman Urdu (Latin letters only)" if language == "roman_urdu" else "Urdu (Urdu script)"
        base_system = (
            f"Translate the provided text into {target}. "
            "Do not answer the question again. Preserve every factual "
            "claim, degree of obligation, negation, name, and qualifier. "
            "Do not add or remove information. Keep the same number "
            "of sentences and their order. Return only translated text."
        )
        glossary = (
            " Ruling terms: keep wajib as wajib, fard as farz, sunna as "
            "sunnat, haram, halal and makruh unchanged, and translate "
            "'make up' a missed prayer as qaza. Never replace one ruling "
            "term with another."
        )
        has_ruling_terms = bool(re.search(
            r"\b(?:wajib|fard|farz|sunnah?|haram|halal|makruh|make[- ]?up|made up)\b",
            answer, re.I,
        ))
        if has_ruling_terms:
            base_system += glossary
        if language == "roman_urdu":
            strict_system = (
                "Translate the English text into Roman Urdu: the Urdu "
                "language written in Latin letters, as people in Pakistan "
                "type it. Every sentence must use Urdu grammar and Urdu "
                "words (hai, hain, ka, ki, ke, mein, se, ko, nahi). Do not "
                "leave any sentence in English. Keep Islamic terms and "
                "names as they are (wajib, sunnat, zakat, Hanafi). "
                "Preserve every claim, negation and degree of obligation; "
                "add nothing. Example: 'Fasting in Ramadan is obligatory.' "
                "-> 'Ramzan ke roze farz hain.' Return only the translation."
            )
        else:
            strict_system = (
                "Translate the English text into Urdu written in Urdu "
                "script only. Do not leave any sentence in English or in "
                "Latin letters, except names that have no Urdu spelling. "
                "Preserve every claim, negation and degree of obligation; "
                "add nothing. Example: 'Fasting in Ramadan is obligatory.' "
                "-> 'رمضان کے روزے فرض ہیں۔' Return only the translation."
            )
        if has_ruling_terms:
            strict_system += glossary
        rules = (
            " Do not add any opening or closing phrase of your own. "
            "Use only Urdu words, never Hindi words (for example never "
            "sthaan, pujan, puja, bhagwan, paap)."
        )
        hints = self._translation_hints(answer, language)
        if hints:
            rules += (
                " Translate these English words this way (do not write this list "
                "or any arrow in your answer): " + "; ".join(hints) + "."
            )
        base_system += rules
        strict_system += rules
        start = time.perf_counter()
        # Three attempts: the second and third are told what was wrong
        # (gemma3:4b often fixes a named word when told).
        problem = None
        for attempt in (1, 2, 3):
            system = base_system if attempt == 1 else strict_system
            if problem:
                system += (
                    f" Your previous translation was rejected: {problem}. "
                    "Translate again and fix that."
                )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": answer},
            ]
            # Attempts 1-2: the main model (qwen3), which translated to Urdu
            # correctly where gemma3 wrote Russian words or "سیراب" for
            # Hajj. Attempt 3: TRANSLATION_MODEL (gemma3) as a second
            # opinion. gemma3 still does the Urdu -> Roman letters step.
            model = None
            if attempt == 3 and settings.TRANSLATION_MODEL:
                model = settings.TRANSLATION_MODEL
                print("[LANGUAGE] Third attempt with the translation model", flush=True)
            try:
                translated = await ollama_client.generate(
                    messages, task="answer", model=model
                )
            except Exception as error:
                print(f"[LANGUAGE] Translation failed: {error}", flush=True)
                return answer + self.TRANSLATION_FALLBACK_NOTE.get(language, "") if fallback else None
            translated = re.sub(
                r"<think>.*?</think>", "", str(translated), flags=re.S | re.I
            ).strip()
            print(
                f"[TIMING] Answer translation: {time.perf_counter() - start:.2f}s",
                flush=True,
            )
            if not translated or len(translated) > max(300, len(answer) * 4):
                print("[LANGUAGE] Translation unusable; keeping verified English", flush=True)
                return answer + self.TRANSLATION_FALLBACK_NOTE.get(language, "") if fallback else None
            translated = self._dedupe_sentences(translated)
            if not self._translation_matches(translated, language):
                problem = f"Translation is not {language}"
            elif not self._legal_terms_preserved(answer, translated, language):
                problem = "Translation changed or dropped a ruling term"
            else:
                problem = self._translation_terms_problem(answer, translated, language)
                if not problem:
                    problem = await self._translation_meaning_problem(
                        answer, translated, language
                    )
                if not problem:
                    return translated
            print(
                f"[LANGUAGE] Rejected translation: {self._preview(translated, 300)}",
                flush=True,
            )
            if attempt < 3:
                print(
                    f"[LANGUAGE] {problem}; retrying with a stricter prompt",
                    flush=True,
                )
            else:
                print(f"[LANGUAGE] {problem}", flush=True)
        print(
            "[LANGUAGE] Translation rejected; keeping verified English",
            flush=True,
        )
        return answer + self.TRANSLATION_FALLBACK_NOTE.get(language, "") if fallback else None
