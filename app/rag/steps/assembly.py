from difflib import SequenceMatcher
import re


class AssemblyMixin:
    """Build the final answer text from verified claims."""

    @classmethod
    def _assemble_differing_views(cls, claims, question=None):
        """Sources that give different rulings: one paragraph per record,
        named by its source, after a short note. None if the verified
        claims come from a single source after all."""
        parts = cls._differing_view_parts(claims, question)
        if not parts:
            return None
        print(f"[RAG ANSWER] Differing views shown by source: {len(parts)}", flush=True)
        return cls._format_differing_views(parts, "english")

    # Labels of a differing-views answer, written by the code itself (not
    # source text), so they are given per language instead of being sent
    # through translation: IndicTrans turned "Scholars" into "عالم" and
    # the source name "IslamQA (Arij Canada)" into "اسلام کیو اے (اریج
    # کینیڈا)", and the Roman step then failed on "مختلف" and fell back
    # to English. Source names stay as they are in every language.
    DIFFERING_VIEW_LABELS = {
        "english": (
            "Scholars have given different answers on this question:",
            "According to {name}: {text}",
        ),
        "urdu": (
            "اس سوال پر علماء نے مختلف جوابات دیے ہیں:",
            "{name} کے مطابق: {text}",
        ),
        "roman_urdu": (
            "Is sawal par ulama ne mukhtalif jawabat diye hain:",
            "{name} ke mutabiq: {text}",
        ),
    }

    @classmethod
    def _format_differing_views(cls, parts, language):
        header, line = cls.DIFFERING_VIEW_LABELS.get(
            language, cls.DIFFERING_VIEW_LABELS["english"]
        )
        lines = [header]
        for name, text in parts:
            lines.append(line.format(name=name, text=text) if name else text)
        return "\n\n".join(lines)

    async def _translate_differing_views(self, parts, language):
        """Translate each view's verified text on its own; the labels and
        source names come from DIFFERING_VIEW_LABELS. None if any view
        cannot be translated (the caller then translates the whole
        answer as before)."""
        translated = []
        for name, text in parts:
            result = await self._translate_verified_answer(
                self._clean_pdf_display_text(text), language, fallback=False
            )
            if not result:
                print(
                    "[LANGUAGE] Differing views: one view not translated; "
                    "translating the whole answer",
                    flush=True,
                )
                return None
            translated.append((name, result))
        return self._format_differing_views(translated, language)

    @classmethod
    def _differing_view_parts(cls, claims, question=None):
        """[(source name, verified text)] per record, or None if the
        verified claims come from a single record after all."""
        groups = {}
        for claim in claims:
            document = claim.get("document") or {}
            key = str(document.get("id") or "")
            groups.setdefault(key, []).append(claim)
        if len(groups) < 2:
            return None
        parts = []
        for group in groups.values():
            metadata = (group[0].get("document") or {}).get("metadata") or {}
            name = " ".join(str(metadata.get("source_name") or "").split())
            # "SeekersGuidance - Batch 2" -> "SeekersGuidance"
            name = re.sub(r"\s*-\s*Batch\s*\d+$", "", name, flags=re.I)
            # "IslamQA - Arij Canada" -> "IslamQA (Arij Canada)": the PDF
            # clean-up later joins words around " - " ("IslamQAArij").
            name = re.sub(r"^(.+?)\s+-\s+(.+)$", r"\1 (\2)", name)
            text = cls._assemble_answer(group, question=question)
            if not text:
                return None
            parts.append((name, text))
        return parts

    @classmethod
    def _assemble_answer(cls, claims, question=None):
        """Format independently verified claims without generating new facts.

        For explicit lists with verified source-numbered evidence, retain the
        source's original item wording and numbering. This is independent of
        Islamic subject matter and does not alter evidence verification.
        """
        question_text = str(question or "").casefold()
        list_requested = bool(re.search(
            r"\b(?:what are|which are|list|name|enumerate|mention)\b",
            question_text,
        ))
        if list_requested:
            numbered = []
            introductions = []
            seen_numbers = set()
            source_ids = set()
            for claim in claims:
                quote = str(claim.get("quote", "")).strip()
                match = re.match(r"^(\d{1,2})[.)]\s+(.+)$", quote, re.S)
                if match:
                    number = int(match.group(1))
                    if number in seen_numbers:
                        continue
                    item = " ".join(match.group(2).split()).strip()
                    if not item:
                        continue
                    seen_numbers.add(number)
                    source_ids.add(claim.get("source_index"))
                    numbered.append((number, item))
                else:
                    text = str(claim.get("text", "")).strip()
                    if text:
                        introductions.append(text)
            # A complete consecutive list from a single passage can be shown
            # without inventing phrasing or merging different narrations.
            indexes = {number for number, _ in numbered}
            if (len(numbered) >= 2 and len(source_ids) == 1
                    and indexes == set(range(1, len(numbered) + 1))):
                # Avoid a potentially misleading or repetitious intro. The
                # individual entries are direct verified source quotations.
                intro = ""
                lines = []
                for number, item in sorted(numbered):
                    if item[-1] not in '.!?':
                        item += '.'
                    lines.append(f"{number}. {item}")
                return (intro + "\n" if intro else "") + "\n".join(lines)

        sentences = []
        seen = []
        list_subjects = set()
        previous_intro = None
        for claim in cls._deduplicate_claims(claims):
            text = claim["text"].strip().rstrip(",;:-/ ")
            # Two sources giving the same whole list ("The five pillars of
            # Islam are A, B, C..." twice, worded differently): keep one.
            if list_requested and text.count(",") >= 3:
                subject = re.match(
                    r"^(.{3,80}?)\s+(?:are|is|include|includes)\b", text, re.I
                )
                if subject and not re.search(r"\bsaid\b", subject.group(1), re.I):
                    subject_key = cls._normalize_text(subject.group(1))
                    if subject_key in list_subjects:
                        continue
                    list_subjects.add(subject_key)
            # "d) if one puts a finger ..." -> "If one puts a finger ..."
            unmarked = cls.LIST_MARKER.sub("", text, count=1)
            if unmarked and unmarked != text:
                text = unmarked[0].upper() + unmarked[1:]
            key = cls._normalize_text(text)
            # Skip exact and near-exact repeats (e.g. "endeavors" /
            # "endeavours" from two sources quoting the same hadith).
            if not key or any(
                key == other
                or SequenceMatcher(None, key, other).ratio() >= 0.92
                for other in seen
            ):
                continue
            seen.append(key)
            if not sentences:
                # Nothing precedes the first sentence to contrast with.
                stripped = cls.LEADING_CONNECTOR.sub("", text, count=1)
                if stripped and stripped != text:
                    text = stripped[0].upper() + stripped[1:]
            # "The Prophet (...) said, A. The Prophet (...) said, B." ->
            # "The Prophet (...) said, A. He also said, B."
            intro = cls.SPEAKER_INTRO.match(text)
            intro_key = (
                cls._normalize_text(intro.group(1)) if intro else None
            )
            if intro and intro_key == previous_intro:
                text = "He also said, " + intro.group(2)
            previous_intro = intro_key
            if text and text[-1] not in ".!?\"')”’":
                text += "."
            if text:
                sentences.append(text)
        return " ".join(sentences)
    LIST_MARKER = re.compile(r"^\s*(?:\(?[a-z]\)|\(?\d{1,2}[.)]|\((?:i|ii|iii|iv|v|vi)\))\s+")

    LEADING_CONNECTOR = re.compile(
        r"^(?:despite this|despite that|however|moreover|furthermore|"
        r"additionally|in addition|also|therefore|thus|nevertheless|"
        r"nonetheless|but|and|so)\b,?\s+",
        re.I,
    )
    SPEAKER_INTRO = re.compile(
        r"^((?:the prophet|the messenger of allah|allah's messenger|"
        r"allah's apostle|the messenger)\b[^.!?]{0,60}?\bsaid),?\s+(\S.*)$",
        re.I | re.S,
    )

    @classmethod
    def _states_ruling(cls, text):
        return bool(cls.LEGAL_STATUS_ANSWER.search(text) or cls.RULING_WORDS.search(text))

    CONDITIONAL_OPENING = re.compile(
        r"^\s*(?:if|when|whenever|unless|in case|however|but|otherwise|"
        r"as for|also|similarly|likewise)\b",
        re.I,
    )
    DIRECT_RULING_WORDS = re.compile(
        r"\b(?:break\w*|invalidat\w*|nullif\w*|void)\b", re.I
    )

    CONDITION_CLAUSE_WORDS = frozenset({
        "if", "when", "whenever", "unless", "case", "however", "but",
        "otherwise", "also", "similarly", "likewise", "then", "the", "a",
        "an", "and", "or", "of", "to", "in", "on", "for", "with", "by",
        "your", "you", "his", "her", "their", "one", "one's", "someone",
        "person", "is", "was", "are", "were", "be", "does", "did", "do",
        "it", "this", "that", "as", "for",
    })

    @classmethod
    def _condition_restates_question(cls, text, question):
        """True when the opening "If ..." clause describes the asker's own
        case ("If your husband uttered the word divorce three times" for
        "...if a husband says talaq three times?"). Such a sentence is
        the answer itself, not a side condition."""
        clause = re.split(r",|\bthen\b", str(text or ""), maxsplit=1)[0]
        def stems(value):
            return {
                word[:4] for word in re.findall(r"[a-z']+", str(value or "").casefold())
                if len(word) >= 3 and word not in cls.CONDITION_CLAUSE_WORDS
            }
        return len(stems(clause) & stems(question)) >= 2

    @classmethod
    def _direct_ruling_first(cls, claims, question=None):
        """Put the plain ruling first. When the answer opens with a
        conditional or follow-up sentence ("If it is done due to a valid
        medical reason ...") and a later claim states the ruling without
        a condition ("Using an inhaler will invalidate the fast."), move
        that claim to the front; the order of the others is kept.
        An opening "If ..." that restates the question is kept first."""
        if len(claims) < 2:
            return claims
        if not cls.CONDITIONAL_OPENING.search(str(claims[0].get("text") or "")):
            return claims
        if question and cls._condition_restates_question(claims[0].get("text"), question):
            return claims
        for claim in claims[1:]:
            text = str(claim.get("text") or "")
            if cls.CONDITIONAL_OPENING.search(text):
                continue
            if cls._states_ruling(text) or cls.DIRECT_RULING_WORDS.search(text):
                print("[RAG ANSWER] Plain ruling moved before conditional claims", flush=True)
                return [claim] + [c for c in claims if c is not claim]
        return claims
