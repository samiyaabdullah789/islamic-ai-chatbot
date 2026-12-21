import re
import time
from app.llm.client import ollama_client


class QueryMixin:
    """Understand the question: language, type, and the search query."""

    # Used to tell an untranslated (English) answer from Roman Urdu.
    ENGLISH_FUNCTION_WORDS = frozenset({
        "the", "is", "are", "was", "were", "of", "to", "and", "that", "it",
        "for", "be", "with", "on", "as", "by", "this", "from", "he", "she",
        "they", "his", "her", "said", "will", "not", "an", "which", "who",
        "upon", "has", "have", "had", "if", "or", "should", "would",
        "there", "their", "them", "one", "you", "your", "can", "may",
    })
    # A question asking for a legal ruling, and the words that state one.
    LEGAL_STATUS_QUESTION = re.compile(
        r"\b(?:wajib|waajib|fard|fardh|farz|obligatory|mandatory|compulsory|"
        r"required|sunnah?|sunnat|recommended|optional|nafl|permissible|"
        r"permitted|allowed|halal|haram|forbidden|prohibited|makruh|"
        r"disliked|jaiz|najaiz|lawful|unlawful)\b",
        re.I,
    )
    @staticmethod
    def _is_hadith_request(question):
        return bool(
            re.search(
                r"\b(?:show|give|quote|share|provide|tell|send)\b"
                r".{0,55}\b(?:hadith|hadees|hadeeth|hadis)\b"
                r"|\b(?:hadith|hadees|hadeeth|hadis)\b"
                r".{0,45}\b(?:text|number|reference)\b",
                question,
                re.I,
            )
        )
    @staticmethod
    def _needs_context(question, conversation_history):
        if not conversation_history:
            return False
        normalized = " ".join(
            question.casefold().strip().split()
        )
        if not normalized:
            return False
        starts = (
            "what about ",
            "how about ",
            "and what about ",
            "but what about ",
            "and ",
            "but ",
            "what if ",
            "does that ",
            "is that ",
            "can they ",
            "do they ",
            "does it ",
            "is it ",
            "can it ",
            "should they ",
            "why is that",
            "why does it ",
            "why do they ",
        )
        if normalized.startswith(starts):
            return True
        # Ordinal and elliptical follow-ups can be longer than five words.
        # Resolve them from the conversation rather than searching literally.
        if re.search(
            r"\b(?:first|second|third|fourth|fifth|sixth|seventh|"
            r"eighth|ninth|tenth|last|previous|former|latter|"
            r"1st|2nd|3rd|[4-9]th)\s+(?:one|item|point|pillar|part)\b",
            normalized,
        ):
            return True
        if re.search(
            r"\b(?:explain|elaborate|expand on|tell me more about)\b"
            r".{0,70}\b(?:one|it|that|this|them|those)\b",
            normalized,
        ):
            return True
        words = re.findall(
            r"\b\w+\b",
            normalized,
        )
        references = {
            "it",
            "its",
            "this",
            "that",
            "these",
            "those",
            "they",
            "them",
            "their",
            "he",
            "she",
            "his",
            "her",
        }
        if (
            len(words) <= 5
            and any(
                word in references
                for word in words
            )
        ):
            return True
        # Longer follow-ups that point back at the previous topic with
        # "it/this/them", e.g. "Can I make it up if I miss it?" after a
        # Witr question. "that" and he/she/his/her are left out: they are
        # common inside self-contained questions ("Can a woman pray if
        # she ...", "the person that ..."). The rewrite step still keeps a
        # standalone question unchanged.
        object_references = {
            "it",
            "its",
            "this",
            "these",
            "those",
            "they",
            "them",
        }
        return (
            len(words) <= 12
            and any(
                word in object_references
                for word in words
            )
        )
    # Phase 2 (Urdu): words the rewrite model mistranslated, e.g.
    # "taaqatwar" (strong) became "afflicted with a disease". Only the
    # entries found in a question are added to the rewrite prompt.
    QUERY_GLOSSARY_ROMAN = {
        "taaqatwar": "strong", "taqatwar": "strong", "taakatwar": "strong",
        "takatwar": "strong", "taqatwer": "strong", "kamzor": "weak",
        "ghussa": "anger", "gussa": "anger", "ghusse": "anger", "gusse": "anger",
        "ghussa ho": "become angry", "pasand": "like, love, wish for",
        "pasand karna": "to love / wish for (something for someone)",
        "bhai": "brother", "behen": "sister", "bahen": "sister",
        "walidain": "parents", "waldain": "parents", "waliden": "parents",
        "maa": "mother", "ammi": "mother", "baap": "father", "abbu": "father",
        "walid": "father", "biwi": "wife", "shohar": "husband", "shauhar": "husband",
        "bache": "children", "bachay": "children", "bachon": "children",
        "rishtedar": "relatives", "rishtedaron": "relatives",
        "parosi": "neighbour", "padosi": "neighbour", "hamsaya": "neighbour",
        "sach": "truth", "jhoot": "lie", "jhooth": "lie",
        "inaam": "reward", "inam": "reward", "sawab": "reward (thawab)",
        "ajr": "reward", "gunah": "sin", "gunaah": "sin", "kabeera": "major sin",
        "namaz": "prayer (salah)", "namaaz": "prayer (salah)",
        "roza": "fast", "roze": "fast", "rozay": "fast", "rozah": "fast",
        "wuzu": "wudu (ablution)", "wazu": "wudu (ablution)", "wudu": "wudu (ablution)",
        "ghusl": "ghusl (ritual bath)", "tayammum": "tayammum",
        "haiz": "menstruation (menses)", "haez": "menstruation (menses)",
        "mahwari": "menstruation (menses)", "nifas": "postnatal bleeding",
        "napaki": "ritual impurity", "napak": "impure", "paak": "pure",
        "khoon": "blood", "peshab": "urine", "qay": "vomit", "ulti": "vomit",
        "balgham": "phlegm", "nakhun": "nails", "nakhoon": "nails",
        "baal": "hair", "chotiyan": "braids", "bhool": "forget",
        # Seen: "nakhun barhana" (to grow the nails) rewritten as "paint her nails".
        "barhana": "to grow / let grow longer", "barhane": "growing / letting grow longer",
        "barhaye": "grow / let grow longer", "barhaana": "to grow / let grow longer",
        "lagana": "to apply / put on", "rangna": "to dye / colour",
        "bhool kar": "forgetfully", "jaan bujh kar": "intentionally",
        # Seen: "jaan boojh kar roza torne" rewritten as "fasting without understanding".
        "jaan boojh kar": "intentionally", "jan boojh kar": "intentionally",
        "sone": "sleeping (or gold only if about money, zakat or jewellery)",
        "sona": "to sleep (or gold only if about money, zakat or jewellery)",
        "so jaye": "falls asleep", "so jata": "falls asleep", "sote": "while sleeping",
        "neend": "sleep",
        "jan bujh kar": "intentionally", "jaan bhooj kar": "intentionally",
        "janboojh kar": "intentionally", "jaanbujh kar": "intentionally",
        "torna": "to break", "torne": "breaking", "tor dena": "to break",
        "tor diya": "broke", "tora": "broke", "tod": "break", "todna": "to break",
        "kaffara": "expiation (kaffara)", "kaffarah": "expiation (kaffara)",
        "kaffara kya": "what is the expiation (kaffara)",
        "khana": "eat / food", "khane": "eat / food", "peena": "drink", "pee": "drink",
        "toot": "break (invalidate)", "tootna": "break (invalidate)",
        "toot jata": "break (invalidate)", "qaza": "make up (a missed act)",
        # Seen: "wuzu kin chizon s toota h?" rewritten as "the correct way to
        # perform wudu" (meaning lost: "toota" was not in this list).
        "toota": "breaks (invalidates)", "tooti": "breaks (invalidates)",
        "tootta": "breaks (invalidates)", "toot jati": "break (invalidate)",
        "kin chizon": "which things", "kin cheezon": "which things",
        "kis cheez": "what thing", "kis chiz": "what thing",
        "safar": "travel", "musafir": "traveller", "qasr": "shorten (prayer)",
        "jumma": "Friday prayer", "jummah": "Friday prayer", "juma": "Friday prayer",
        "lambi": "long", "choti": "short", "chhoti": "short",
        "zakat": "zakat", "zakaat": "zakat", "sadqa": "charity (sadaqa)",
        "sadqah": "charity (sadaqa)", "ghair muslim": "non-Muslim",
        "gair muslim": "non-Muslim", "ghareeb": "poor", "gharib": "poor",
        "maal": "wealth", "saal": "year", "talaq": "divorce", "talaaq": "divorce",
        "nikah": "marriage contract (nikah)", "shadi": "marriage",
        "tilawat": "recitation", "chhoo": "touch", "choo": "touch",
        "chhoona": "touch", "tarjuma": "translation", "tarjume": "translation",
        "jaiz": "permissible", "najaiz": "impermissible", "makruh": "disliked (makruh)",
        "farz": "obligatory (fard)", "wajib": "wajib", "sunnat": "sunnah", "nafl": "voluntary (nafl)",
        "arkan": "pillars", "rukn": "pillar", "niyat": "intention", "niyyat": "intention",
        "naseehat": "advice", "nasihat": "advice", "hadees": "hadith",
        "nabi": "the Prophet", "rasool": "the Messenger", "huzoor": "the Prophet",
        "jannat": "Paradise", "jahannam": "Hell", "dozakh": "Hell", "darwaza": "gate",
        "dua": "supplication (dua)", "tauba": "repentance", "sabr": "patience",
        "shukr": "gratitude", "sulook": "treatment", "haqdar": "deserving",
        "asal": "truly, real", "mutabiq": "according to", "momin": "believer",
        "kafir": "disbeliever", "shak": "doubt", "dobara": "again (repeat)",
        "chhor": "miss / leave", "chhorna": "miss / leave", "kaam": "work",
        "sheher": "city", "shehar": "city", "imtehan": "exam",
        "hawai jahaz": "airplane", "jahaz": "airplane", "masjid": "mosque",
        "aurat": "woman", "aurton": "women", "mard": "man",
        # Seen: "namaz mein kitne farz hain" (the fard acts inside the prayer)
        # read as "how many obligatory prayers are there".
        "faraiz": "obligatory acts (fara'id, integrals)",
        "faraez": "obligatory acts (fara'id, integrals)",
        "mein kitne farz": "how many obligatory acts (fard, integrals) are within",
        "ke farz": "the obligatory acts (fard, integrals) of",
    }
    QUERY_GLOSSARY_URDU = {
        "طاقتور": "strong", "کمزور": "weak", "غصہ": "anger", "غصے": "anger",
        "پسند": "like, love, wish for", "بھائی": "brother", "بہن": "sister",
        "والدین": "parents", "ماں": "mother", "باپ": "father", "سچ": "truth",
        "جھوٹ": "lie", "انعام": "reward", "ثواب": "reward (thawab)", "اجر": "reward",
        "گناہ": "sin", "نماز": "prayer (salah)", "روزہ": "fast", "روزے": "fast",
        "روزوں": "fasts", "وضو": "wudu (ablution)", "غسل": "ghusl (ritual bath)",
        # Seen: "کیا سونے سے وضو ٹوٹ جاتا ہے؟" rewritten as "washing with water"
        # (سونا is both "to sleep" and "gold").
        "سونے": "sleeping (or gold only if the question is about money, zakat or jewellery)",
        "سونا": "to sleep (or gold only if the question is about money, zakat or jewellery)",
        "سو جائے": "falls asleep", "سو جاتا": "falls asleep", "سوتے": "while sleeping",
        "نیند": "sleep",
        "حیض": "menstruation (menses)", "خون": "blood", "بلغم": "phlegm",
        "ناخن": "nails", "بھول": "forget", "قضا": "make up (a missed act)",
        "سفر": "travel", "قصر": "shorten (prayer)", "جمعہ": "Friday prayer",
        "زکوٰۃ": "zakat", "زکوۃ": "zakat", "زکات": "zakat", "صدقہ": "charity (sadaqa)",
        "غیر مسلم": "non-Muslim", "طلاق": "divorce", "نکاح": "marriage contract (nikah)",
        "قرآن": "Quran", "ترجمہ": "translation", "ترجمے": "translation",
        "چھو": "touch", "جائز": "permissible", "ناجائز": "impermissible",
        "فرض": "obligatory (fard)", "واجب": "wajib", "سنت": "sunnah",
        "ارکان": "pillars", "بنیاد": "foundation", "نیت": "intention",
        "نصیحت": "advice", "نبی": "the Prophet", "جنت": "Paradise",
        "سلوک": "treatment", "حقدار": "deserving", "شک": "doubt",
        "دوبارہ": "again (repeat)", "ہوائی جہاز": "airplane", "امام": "imam",
        "لمبی": "long", "چھوٹی": "short", "عورت": "woman", "مسجد": "mosque",
        # Seen: "نماز میں کتنے فرض ہیں" (the fard acts inside the prayer)
        # read as "how many obligatory prayers are there".
        "فرائض": "obligatory acts (fara'id, integrals)",
        "میں کتنے فرض": "how many obligatory acts (fard, integrals) are within",
        "کے فرض": "the obligatory acts (fard, integrals) of",
    }

    @classmethod
    def _query_glossary_hints(cls, question):
        """Glossary lines for the words of this question only."""
        text = str(question or "")
        hints = []
        if re.search(r"[؀-ۿ]", text):
            for word, meaning in cls.QUERY_GLOSSARY_URDU.items():
                if word in text:
                    hints.append(f"{word} = {meaning}")
        else:
            words = re.findall(r"[a-z']+", text.casefold())
            joined = " " + " ".join(words) + " "
            for word, meaning in cls.QUERY_GLOSSARY_ROMAN.items():
                if f" {word} " in joined:
                    hints.append(f"{word} = {meaning}")
        return list(dict.fromkeys(hints))[:20]

    # Madhhab names belong to fiqh answers. "What should a Muslim wish for
    # his brother?" answered from a Hanafi article is not a Hanafi ruling.
    YES_NO_QUESTION = re.compile(
        r"^\s*(?:can|may|is|are|do|does|did|should|must|am|will|would|could|"
        r"shall|has|have)\b",
        re.I,
    )
    FIQH_QUESTION_WORDS = re.compile(
        r"\b(?:ruling|rule|rulings|hukm|fatwa|wudu|wudhu|ablution|ghusl|"
        r"tayammum|prayers?|salah|salat|namaz|fast|fasting|zaka[th]|hajj|umrah|"
        r"nikah|marriage|divorce|talaq|iddah?|inheritance|menses|menstruat\w*|"
        r"period|haid|hayd|impur\w*|najas\w*|qurbani|sacrifice|witr|tarawih|"
        r"qasr|shorten\w*|travel\w*|mahr|nisab|purif\w*|halal|haram|valid|"
        r"invalid\w*|permissib\w*|impermissib\w*|obligat\w*)\b",
        re.I,
    )
    HOW_TO_QUESTION = re.compile(r"^\s*how\s+(?:do|should|can|to|does|must)\b", re.I)

    @classmethod
    def _is_fiqh_question(cls, question):
        question = str(question or "")
        return bool(
            cls._is_ruling_question(question)
            or cls.YES_NO_QUESTION.search(question)
            or cls.HOW_TO_QUESTION.search(question)
            or cls.FIQH_QUESTION_WORDS.search(question)
        )

    @staticmethod
    def _detect_language(question):
        if re.search(r"[؀-ۿ]", question):
            return "urdu"
        words = set(
            re.findall(r"[a-z]+", question.casefold())
        )
        markers = {
            "kya", "kia", "kyun", "kion",
            "kaise", "kaisa", "kaisi",
            "kese", "kesy", "kis",
            "mein", "mai", "hain", "hai",
            "hota", "hoti", "hote",
            "chahiye", "chahye",
            "karna", "karni", "karo",
            "sath", "saath",
            "walidain", "waliden",
            "maa", "baap",
            "namaz", "roza",
            "gunah", "sawab",
            "batao", "btao",
            "mujhe", "mje",
            "apne", "apni",
            "unka", "unki",
            "unke", "hum",
            "aur", "se", "ke", "ko", "ki", "ka",
            # Common Roman Urdu question words, verbs and particles.
            # Words that are also normal English ("to", "main", "do")
            # are deliberately not listed.
            "agar", "jaye", "jaaye", "jae", "ho", "hoga", "hogi",
            "honge", "sakta", "sakti", "sakte", "kitna", "kitni",
            "kitne", "kab", "kahan", "kaun", "kon", "koi", "kuch",
            "nahi", "nahin", "nhi", "ya", "bhi", "karein", "karen",
            "karte", "karti", "kare", "karun", "dena", "dene", "deni",
            "lena", "lene", "leni", "batayen", "bataen", "bataiye",
            "bataye", "btayen", "tareeqa", "tarika", "tariqa",
            "tareeka", "liye", "lie", "jata", "jati", "jate", "raha",
            "rahi", "rahe", "gaya", "gayi", "gai", "mera", "meri",
            "mere", "yeh", "woh", "wo", "toot", "chhoot", "chhut",
            "jaiz", "najaiz", "sunnat", "namaaz", "roze", "rozay",
            "par", "pe",
            # SMS spellings: "h" = hai. ("s" = se is left out: "Allah's" -> "s").
            "h", "wuzu", "wazu", "kin", "chizon", "cheezon", "toota", "tooti",
        }
        strong = {
            "kya", "kia", "kyun", "kion",
            "kaise", "kaisa", "kaisi",
            "kese", "kesy", "mein",
            "hain", "hota", "hoti",
            "chahiye", "chahye",
            "walidain", "waliden",
            "mujhe", "mje",
            "batao", "btao",
            # "sakta" and "tariqa" are left out: they also appear in
            # English text as tajwid / Sufi terms.
            "agar", "jaye", "jaaye", "hoga", "hogi",
            "sakti", "sakte", "kitna", "kitni", "kitne", "kaun",
            "kahan", "nahi", "nahin", "nhi", "karein", "karun",
            "batayen", "bataen", "bataiye", "bataye", "btayen",
            "tareeqa", "tarika", "tareeka", "liye",
            "jata", "jati", "gaya", "gayi", "chhoot", "najaiz",
            "kis",
            # Seen: "wuzu kin chizon s toota h?" detected as English.
            "kin", "chizon", "cheezon", "chizen", "cheezen", "toota", "tooti", "toot",
        }
        matches = words & markers
        # Weak markers alone must also make up a real share of the
        # question, so an English question quoting a short Urdu phrase
        # (e.g. "tum azad ho meri tarf se") stays English.
        if matches & strong or (
            len(matches) >= 3
            and len(matches) >= 0.2 * len(words)
        ):
            return "roman_urdu"
        # A question with a Roman Urdu marker and no English function
        # word at all is Roman Urdu. Seen: "saare h maslak m namazein to
        # 5 h farz hena" (only "h" matched) was answered as English.
        # Words that are also Roman Urdu ("to", "is", "in", "or", "me",
        # "he", "do", "main") are not counted as English here.
        english_words = {
            "the", "a", "an", "are", "was", "were", "be", "been", "am",
            "of", "on", "at", "for", "with", "from", "by", "about",
            "what", "which", "who", "whom", "whose", "when", "where",
            "why", "how", "can", "could", "should", "would", "will",
            "shall", "may", "might", "must", "does", "did", "has",
            "have", "had", "i", "my", "you", "your", "she", "it", "its",
            "we", "they", "them", "their", "this", "that", "these",
            "those", "if", "and", "not", "there", "any", "all", "after",
            "before", "during", "while", "than", "allowed", "permissible",
        }
        if matches and not words & english_words:
            return "roman_urdu"
        return "english"
    @staticmethod
    def _clean_rewrite(text):
        # Remove any reasoning block, keep the first non-empty
        # line, and strip common labels the model may add.
        text = re.sub(
            r"<think>.*?</think>",
            "",
            str(text),
            flags=re.S | re.I,
        )
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]
        if not lines:
            return ""
        candidate = re.sub(
            r"^(?:english\s+)?(?:search\s+)?query\s*:\s*",
            "",
            lines[0],
            flags=re.I,
        )
        candidate = candidate.strip().strip('"').strip("'")
        return " ".join(candidate.split())
    async def _build_retrieval_query(
        self,
        question,
        conversation_history,
    ):
        question = question.strip()
        needs_context = self._needs_context(
            question,
            conversation_history,
        )
        language = self._detect_language(question)
        print(
            f"[LANGUAGE] Detected: {language}",
            flush=True,
        )
        # Sources are English, so non-English questions are
        # translated even when they need no history.
        if not needs_context and language == "english":
            print(
                "[RAG] Standalone English question: "
                "Skipping query rewriting",
                flush=True,
            )
            return question
        if needs_context:
            history_text = "\n".join(
                f"{item.get('role', 'user')}: "
                f"{str(item.get('content', ''))[:300]}"
                for item in conversation_history[-4:]
            )
        else:
            history_text = "None"
        if language == "english":
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user's follow-up as "
                        "one standalone English search query. "
                        "Replace pronouns, ordinal references "
                        "(the third one, the second point), and vague references "
                        "(it, that, they) with the specific topic "
                        "they refer to in the history, usually the "
                        "most recent user question. "
                        "Do not answer the question. "
                        "Do not invent religious rulings. "
                        "Output only the query."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Conversation history:\n{history_text}\n\n"
                        f"Current question: {question}"
                    ),
                },
            ]
        else:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Convert the user's question into ONE "
                        "short English search query (at most 20 "
                        "words) for an English Islamic source "
                        "database. Keep every concept in the "
                        "question. Use the plain English wording "
                        "such texts would use, and you may add one "
                        "or two close synonyms of the key terms. "
                        "Use conversation context only to "
                        "resolve unclear references. "
                        "Preserve meaning and Islamic terminology. "
                        "Translate the question faithfully: if it asks what "
                        "someone should do, wish or say, what the Prophet "
                        "said or advised, or who or what something is, keep "
                        "it that kind of question; do not turn it into a "
                        "question about a 'ruling'. "
                        "Do not answer or add facts. "
                        "Output only the English query."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Context: {history_text}\n"
                        f"Question: {question}"
                    ),
                },
            ]
            hints = self._query_glossary_hints(question)
            if hints:
                messages[0]["content"] += (
                    " Word meanings for this question (use them): "
                    + "; ".join(hints) + "."
                )
                print(f"[LANGUAGE] Glossary hints: {'; '.join(hints)}", flush=True)
        start = time.perf_counter()
        rewritten = await ollama_client.generate(
            messages,
            task="rewrite",
        )
        print(
            "[TIMING] Follow-up rewriting: "
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )
        rewritten = self._clean_rewrite(rewritten)
        if not rewritten or len(rewritten) > 350:
            print(
                "[RAG] WARNING: Rewrite unusable, falling back "
                "to the original question "
                f"(language={language})",
                flush=True,
            )
            return question
        return rewritten
    @staticmethod
    def _requested_count(question):
        """Only infer a target count when the question asks for a list.

        Avoid treating years, hadith numbers or other incidental digits as
        the requested list size. This does not know any Islamic answer.
        """
        q = " ".join(str(question).casefold().split())
        number = r"(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten)"
        patterns = (
            rf"\b(?:list|name|enumerate|mention|give|provide)\s+(?:the\s+)?{number}\b",
            rf"\b(?:what|which)\s+are\s+(?:the\s+)?{number}\b",
            rf"\b{number}\s+(?:[a-z-]+\s+){{0,2}}(?:pillars|principles|types|kinds|examples|"
            rf"benefits|reasons|steps|items|points|prayers|conditions)\b",
        )
        for pattern in patterns:
            match = re.search(pattern, q)
            if match:
                word = match.group(1)
                count = int(word) if word.isdigit() else {
                    "two": 2, "three": 3, "four": 4, "five": 5,
                    "six": 6, "seven": 7, "eight": 8, "nine": 9,
                    "ten": 10,
                }[word]
                return count if 2 <= count <= 10 else None
        return None
    @staticmethod
    def _definition_topic(query):
        """Extract the subject of a short definition question, without fixed topics."""
        text = " ".join(str(query).strip().split())
        patterns = (
            r"^what\s+(?:is|are)\s+(?:the\s+)?(.+?)\??$",
            r"^define\s+(.+?)\??$",
            r"^what\s+does\s+(.+?)\s+mean\??$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, re.I)
            if not match:
                continue
            topic = re.sub(
                r"\s+(?:in islam|according to islam|in the religion of islam)\s*$",
                "", match.group(1), flags=re.I,
            ).strip(" ?.!")
            # 'What is the importance of Salah?' is an explanatory
            # question, not a request to define 'importance of Salah'.
            if re.match(
                r"^(?:importance|significance|benefits?|virtues?|"
                r"rewards?|rulings?|status|role|purpose)\s+of\b",
                topic, re.I,
            ):
                return None
            if 2 <= len(topic) <= 65 and len(topic.split()) <= 7:
                return topic
        return None

    @classmethod
    def _is_legal_status_question(cls, question):
        return bool(cls.LEGAL_STATUS_QUESTION.search(str(question or "")))

    NULLIFIER_QUESTION = re.compile(
        r"\b(?:break|breaks|breaking|invalidat\w*|nullif\w*|spoil\w*|void)\b"
        r".*\b(?:wudu|wudhu|wuzu|ablution|ghusl|fast|fasting|roza|prayer|salah|salat|namaz)\b",
        re.I,
    )

    @classmethod
    def _is_ruling_question(cls, question):
        """Legal-status questions ("is it halal?") and nullifier questions
        ("does bleeding break wudu?"): both are often answered by records
        of different schools."""
        return cls._is_legal_status_question(question) or bool(
            cls.NULLIFIER_QUESTION.search(str(question or ""))
        )
