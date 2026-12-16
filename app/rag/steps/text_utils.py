import json
import math
import re
import unicodedata
from app.rag.record_references import record_references


class TextUtilsMixin:
    """Small text helpers shared by every step."""

    @staticmethod
    def _clean_pdf_display_text(text):
        """Repair PDF extraction artifacts without rewriting hadith content.
        Only join split words with an explicit spaced hyphen. Leave normal
        compounds (e.g. mother-in-law) and meaningful punctuation intact.
        """
        if not isinstance(text, str):
            return str(text)
        text = unicodedata.normalize("NFKC", text)
        # Example: "re - ward" / "re -\nward" -> "reward".
        text = re.sub(r"(?<=[A-Za-z])\s+-\s+(?=[A-Za-z])", "", text)
        # Example: "re-\nward" -> "reward" (PDF line-wrap only).
        text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[A-Za-z])", "", text)
        return text
    @staticmethod
    def _normalize_text(text):
        if not isinstance(text, str):
            return ""
        text = unicodedata.normalize("NFKC", text)
        # Rejoin words split by PDF line-break hyphens,
        # e.g. "re -\nward" or "un - dutiful". A hyphen
        # followed by whitespace is never part of a real
        # compound such as "so-and-so".
        text = re.sub(r"(?<=\w)\s*-\s+(?=\w)", "", text)
        return " ".join(
            re.findall(r"[^\W_]+", text.casefold())
        )
    @staticmethod
    def _split_sections(content):
        match = re.search(
            r"Question:\s*(.*?)\s*Answer:\s*(.*)",
            str(content),
            flags=re.I | re.S,
        )
        if match:
            return (
                match.group(1).strip(),
                match.group(2).strip(),
            )
        return "", str(content).strip()
    @staticmethod
    def _parse_json(raw_response):
        cleaned = str(raw_response).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                cleaned,
                flags=re.I,
            ).strip()
        result = json.loads(cleaned)
        if not isinstance(result, dict):
            raise ValueError("Expected JSON object")
        return result
    @staticmethod
    def _preview(text, limit=220):
        return " ".join(str(text).split())[:limit]
    @staticmethod
    def _refuse(stage, message):
        print(
            f"[RAG] Refusal stage: {stage}",
            flush=True,
        )
        return message
    def _log_documents(self, label, documents, limit):
        if not self.DEBUG_LOGGING:
            return
        shown = documents[:limit]
        print(
            f"[RAG DEBUG] ===== {label} "
            f"(showing {len(shown)} of {len(documents)}) =====",
            flush=True,
        )
        for position, document in enumerate(shown):
            metadata = document.get("metadata") or {}
            content = str(document.get("content", ""))
            question_text, answer_text = (
                self._split_sections(content)
            )
            distance = document.get("distance")
            if (
                isinstance(distance, (int, float))
                and not isinstance(distance, bool)
                and math.isfinite(distance)
            ):
                distance_text = f"{float(distance):.4f}"
            else:
                distance_text = "n/a"
            print(
                f"[RAG DEBUG] #{position} "
                f"id={document.get('id')} | "
                f"source={metadata.get('source_name', 'Unknown')} | "
                f"madhhab={metadata.get('madhhab') or 'Not specified'} | "
                f"distance={distance_text} | "
                f"chars={len(content)} | "
                f"has_question_header={bool(question_text)}",
                flush=True,
            )
            print(
                f"[RAG DEBUG]    Q: "
                f"{self._preview(question_text) or '(none)'}",
                flush=True,
            )
            print(
                f"[RAG DEBUG]    A: "
                f"{self._preview(answer_text)}",
                flush=True,
            )
    @staticmethod
    def _build_citation(document):
        metadata = document.get("metadata") or {}
        # JSON Q&A records (e.g. SeekersGuidance) ingested with citation
        # metadata get a traceable citation: record ID, title and link.
        # Hadith / PDF documents keep the original format below, which
        # the Bukhari regression eval parses ("Volume X, Book Y, Hadith Z").
        record_id = str(metadata.get("record_id") or "").strip()
        url = str(metadata.get("url") or "").strip()
        # islamqa.org records from the cleaner carry "·Original:<old site>"
        # after the link; show only the islamqa.org link.
        url = re.split(r"\s*·\s*Original\s*:", url)[0].strip()
        if record_id or url:
            def clean(value):
                return " ".join(
                    str(value).replace("[", "(").replace("]", ")").split()
                )
            title = clean(metadata.get("title") or "")
            label = clean(record_id)
            if title:
                label = f"{label}: {title}" if label else title
            record_parts = [
                clean(metadata.get("source_name") or "Unknown source")
            ]
            if label:
                record_parts.append(label)
            madhhab = clean(metadata.get("madhhab") or "")
            if madhhab and madhhab.casefold() != "mixed":
                record_parts.append(f"Madhhab: {madhhab}")
            if url:
                record_parts.append(clean(url))
            return "[" + " \u2014 ".join(record_parts) + "]"
        parts = [
            str(
                metadata.get("source_name")
                or "Unknown source"
            )
        ]
        for key, label in (
            ("volume", "Volume"),
            ("book", "Book"),
            ("hadith_number", "Hadith"),
        ):
            value = metadata.get(key)
            if value is not None and str(value).strip():
                parts.append(f"{label} {value}")
        madhhab = metadata.get("madhhab")
        if (
            isinstance(madhhab, str)
            and madhhab.strip()
            and madhhab.strip().casefold() != "mixed"
        ):
            parts.append(
                f"Madhhab: {madhhab.strip()}"
            )
        return "[" + ", ".join(parts) + "]"
    @staticmethod
    def _display_record_citation(document):
        """User-facing reference for one fatwa record, one line per
        record so each date and scholar stays with its own fatwa:
        "[Sources \u2014 Fatwa: <title> \u2014 Answered by: <scholar>
        \u2014 Date: <date> \u2014 Books: <book>; <book>]".
        Parts that are missing are left out. Scholar, date and books come
        from the JSON source file (record_references), the title from the
        stored metadata. No source name, record ID, link or madhhab."""
        metadata = document.get("metadata") or {}
        def clean(value):
            # " \u2014 " separates the parts; keep it out of the values.
            return " ".join(
                str(value or "")
                .replace("[", "(").replace("]", ")")
                .replace("\u2014", "-")
                .split()
            )
        name = "Sources"
        source_id = metadata.get("source_id")
        record_id = metadata.get("record_id")
        try:
            books = record_references.get(source_id, record_id)
        except Exception as error:
            print(f"[REFERENCES] Lookup failed: {error}", flush=True)
            books = []
        books = [clean(book) for book in books if clean(book)]
        try:
            date = clean(record_references.date(source_id, record_id))
        except Exception as error:
            print(f"[REFERENCES] Date lookup failed: {error}", flush=True)
            date = ""
        try:
            scholar = clean(record_references.answered_by(source_id, record_id))
        except Exception as error:
            print(f"[REFERENCES] Scholar lookup failed: {error}", flush=True)
            scholar = ""
        title = clean(metadata.get("title"))
        parts = []
        if title:
            parts.append(f"Fatwa: {title}")
        if scholar:
            parts.append(f"Answered by: {scholar}")
        if date:
            parts.append(f"Date: {date}")
        if books:
            parts.append("Books: " + "; ".join(books))
        if parts:
            return f"[{name} \u2014 " + " \u2014 ".join(parts) + "]"
        return f"[{name}]"

    @staticmethod
    def _strip_accents(text):
        """"namāz nahīn Ramzān mīṁ" -> "namaz nahin Ramzan mim". Canonical
        decomposition only, so ﷺ is kept as it is."""
        text = unicodedata.normalize("NFD", str(text))
        text = re.sub(r"[\u0300-\u036f]", "", text)
        return unicodedata.normalize("NFC", text).replace("\u2019", "'").replace("\u2018", "'")

    @staticmethod
    def _dedupe_sentences(text):
        """Drop a sentence repeated word for word (two sources stating the
        same thing can translate to the same sentence)."""
        parts = re.split(r"(?<=[.!?۔])\s+", str(text).strip())
        seen = set()
        kept = []
        for part in parts:
            key = " ".join(re.findall(r"\w+", part.casefold()))
            if key and key in seen:
                continue
            seen.add(key)
            kept.append(part)
        return " ".join(kept)
