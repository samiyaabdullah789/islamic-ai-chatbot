import re
import unicodedata
from app.rag.record_references import record_references


class MadhhabMixin:
    """Madhhab selection, filtering and attribution."""

    @staticmethod
    def _madhhab_instruction(
        madhhab,
        general_question,
    ):
        if madhhab is None:
            return (
                "No Madhhab was selected. "
                "Do not combine conflicting "
                "school-specific rulings."
            )
        if general_question:
            return (
                f"The user selected {madhhab}. "
                "This is classified as a general question. "
                "Do not misattribute rulings "
                "from another school."
            )
        return (
            f"The selected Madhhab is {madhhab}. "
            f"Use only evidence supporting the "
            f"{madhhab} school. "
            "Do not substitute another school's ruling."
        )

    SCHOOL_TEXT_PATTERNS = {
        "Hanafi": re.compile(r"\bhanaf(?:i|is|ite|ites|iyya)\b", re.I),
        "Shafi'i": re.compile(r"\bshafi(?:['\u2019\u02bf`]?i)?(?:s|tes?|yya)?\b", re.I),
        "Maliki": re.compile(r"\bmalik(?:i|is|ite|ites|iyya)\b", re.I),
        "Hanbali": re.compile(r"\bhanbal(?:i|is|ite|ites)\b", re.I),
    }

    @staticmethod
    def _madhhab_policy_active(madhhab, general_question):
        return bool(
            madhhab
            and madhhab.casefold() != "general"
            and not general_question
        )

    @classmethod
    def _metadata_school(cls, document):
        """The school in a document's metadata, spelled as in
        ALLOWED_MADHHABS, or None for hadith, Mixed and general records."""
        metadata = (document or {}).get("metadata") or {}
        key = re.sub(r"[^a-z]", "", unicodedata.normalize(
            "NFKC", str(metadata.get("madhhab") or "")
        ).casefold())
        for school in cls.ALLOWED_MADHHABS:
            if re.sub(r"[^a-z]", "", school.casefold()) == key:
                return school
        return "Shafi'i" if key == "shafi" else None

    @classmethod
    def _prioritize_selected_madhhab(cls, documents, madhhab):
        """Stable order: selected school, then records without a school
        (hadith, Mixed, general), then other schools."""
        def rank(document):
            school = cls._metadata_school(document)
            if school is None:
                return 1
            return 0 if school == madhhab else 2
        ordered = sorted(documents, key=rank)
        if ordered != documents:
            print(
                f"[RAG MADHHAB] Moved {madhhab} passages first",
                flush=True,
            )
        return ordered

    @classmethod
    def _reserve_selected_madhhab(cls, documents, madhhab, limit, reserve=4):
        """Keep the normal top `limit`, but swap in up to `reserve` records
        of the selected school that ranked below it, replacing the
        lowest-ranked records of other kinds."""
        top = list(documents[:limit])
        extra = [
            d for d in documents[limit:]
            if cls._metadata_school(d) == madhhab
        ][:reserve]
        for document in extra:
            for position in range(len(top) - 1, -1, -1):
                if cls._metadata_school(top[position]) != madhhab:
                    del top[position]
                    top.append(document)
                    break
        if extra:
            print(
                f"[RAG MADHHAB] Kept {len(extra)} {madhhab} record(s) "
                f"ranked below {limit}",
                flush=True,
            )
        return top

    @classmethod
    def _apply_madhhab_policy(cls, claims, madhhab):
        """With a madhhab selected: if any claim gives the selected
        school's position, drop claims that give another school's
        position and put the selected school first. If none does, keep
        the other schools' claims and return True so a note is added.
        Claims naming no school (hadith, general) are always kept.
        """
        selected, neutral, other = [], [], []
        for claim in claims:
            text = str(claim.get("text") or "")
            named = {
                school for school, pattern in cls.SCHOOL_TEXT_PATTERNS.items()
                if pattern.search(text)
            }
            school = (
                cls._metadata_school(claim.get("document"))
                or cls._record_school(claim)
            )
            if madhhab in named or (school == madhhab and not named):
                selected.append(claim)
            elif named or (school and school != madhhab):
                other.append(claim)
            else:
                neutral.append(claim)
        if selected:
            if other:
                print(
                    f"[RAG MADHHAB] Removed {len(other)} other-school "
                    f"claim(s); kept {madhhab}",
                    flush=True,
                )
            return selected + neutral, False
        if other:
            print(
                f"[RAG MADHHAB] No {madhhab} claim found; keeping "
                "other schools with a note",
                flush=True,
            )
            return neutral + other, True
        return claims, False

    @classmethod
    def _record_madhhab(cls, claim):
        metadata = (claim.get("document") or {}).get("metadata") or {}
        value = str(metadata.get("madhhab") or "").strip()
        return value if value in cls.ALLOWED_MADHHABS else None

    # Standard reference works of one school only. Used to name the school
    # of a record whose metadata has none, e.g. an answer citing only
    # "Ibn 'Abidin, Radd al-Muhtar" is a Hanafi answer.
    SCHOOL_BOOKS = {
        "Hanafi": re.compile(
            r"\b(?:Ibn\s*[`'\u2018\u2019\u02bf]?\s*Abidin|Radd al-Muhtar|Maraqi al-Falah|"
            r"Nur al-Idah|Shurunbulali|Tahtawi|Hidaya|Marghinani|Kasani|Bada.i|"
            r"Fatawa Hindiyya|Durr al-Mukhtar|Haskafi|Hadiyya al-.Ala.iyya)\b", re.I),
        "Shafi'i": re.compile(
            r"\b(?:Minhaj al-Talibin|Mughni al-Muhtaj|Shirbini|Tuhfat al-Muhtaj|Fath al-Mu.in|Malibari|Sharh al-Muhadhdhab|"
            r"Haytami|Nihayat al-Muhtaj|Ramli|Umdat al-Salik|Reliance of the Traveller)\b", re.I),
        "Maliki": re.compile(
            r"\b(?:Mukhtasar Khalil|Dardir|Dasuqi|Sharh al-Kabir|Risala|Ibn Abi Zayd)\b", re.I),
        "Hanbali": re.compile(
            r"\b(?:Buhuti|Kashshaf al-Qina|Rawd al-Murbi|Zad al-Mustaqni|Ibn Qudama)\b", re.I),
    }

    @classmethod
    def _record_school(cls, item):
        """School of a fatwa record (passage or claim): metadata first;
        otherwise the one school the answer names or cites books of.
        None when unknown or when the answer covers several schools."""
        school = cls._record_madhhab(item)
        if school:
            return school
        if not cls._is_record_passage(item):
            return None
        text = str(item.get("source_answer") or "")
        named = {
            name for name, pattern in cls.SCHOOL_TEXT_PATTERNS.items()
            if pattern.search(text)
        }
        if len(named) == 1:
            return next(iter(named))
        if named:
            return None
        # The record's reference list (from its JSON source) usually names
        # the school's books even when the answer text does not.
        metadata = (item.get("document") or {}).get("metadata") or item.get("metadata") or {}
        try:
            books = " ; ".join(record_references.get(
                metadata.get("source_id"), metadata.get("record_id")
            ))
        except Exception:
            books = ""
        cited = {
            name for name, pattern in cls.SCHOOL_BOOKS.items()
            if pattern.search(text) or pattern.search(books)
        }
        return next(iter(cited)) if len(cited) == 1 else None

    KEEP_CAPITAL = frozenset({
        "allah", "imam", "shaykh", "sheikh", "prophet", "messenger", "abu",
        "ibn", "qur'an", "quran", "ramadan", "hajj", "friday", "muslims",
    })

    @classmethod
    def _attribute_madhhab(cls, claims, selected_madhhab=None):
        """R: name the school a fatwa ruling belongs to.

        Hanafi and Shafi'i records can give opposite rulings; without the
        school's name the user cannot tell which one they were given. The
        name comes from the record's metadata, not from the model.
        """
        result = []
        previous = None
        for claim in claims:
            school = cls._record_school(claim) if cls._is_record_passage(claim) else None
            text = cls.LIST_MARKER.sub("", str(claim.get("text") or "").strip(), count=1)
            if (
                school
                and school != selected_madhhab
                and school != previous
                and text
                and not re.search(re.escape(school.split("'")[0]), text, re.I)
                # "According to Abu Yusuf and Muhammad, ..." already names
                # whose position it is.
                and not re.match(r"(?i)according to\b", text)
            ):
                # A first sentence has nothing to contrast with.
                text = re.sub(r"^(?:however|moreover|further(?:more)?|also|but|and|so)\b,?\s+", "", text, flags=re.I) or text
                first = re.match(r"[A-Za-z']+", text)
                word = first.group(0) if first else ""
                source = str(claim.get("source_answer") or "")
                # Keep the capital for a proper noun ("Tarawih", "Imam"):
                # the record writes it capitalised in the middle of a sentence.
                second = re.match(r"[A-Za-z']+\s+([A-Za-z])", text)
                proper = bool(word) and (
                    word.isupper() and len(word) > 1
                    or word.casefold() in cls.KEEP_CAPITAL
                    or bool(second and second.group(1).isupper())
                    or re.search(r"[a-z,;]\s+" + re.escape(word) + r"\b", source)
                    and not re.search(r"[a-z,;]\s+" + re.escape(word.lower()) + r"\b", source)
                )
                if word and not proper:
                    text = text[0].lower() + text[1:]
                claim = {**claim, "text": f"According to the {school} school, {text}"}
            previous = school
            result.append(claim)
        return result
