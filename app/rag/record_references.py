"""Book references, dates and scholars of fatwa Q&A records (e.g. SeekersGuidance).

The "references", "date" and "answered_by" fields of each record were not stored in ChromaDB at
ingestion. It is read here, read-only, from the registered JSON source
files, so no re-ingestion is needed. Retrieval and answers are unchanged;
only the user-facing citation line uses it.
"""
import json
import threading
import time
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]


def _clean(value) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).strip()


class RecordReferences:

    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False
        self._references = {}
        self._dates = {}
        self._answered_by = {}

    @staticmethod
    def _references_of(record) -> list[str]:
        value = record.get("references")
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        result = []
        for item in value:
            text = _clean(item)
            if text and text not in result:
                result.append(text)
        return result

    @staticmethod
    def _json_sources():
        from app.db.session import SessionLocal
        from app.models.source import Source

        db = SessionLocal()
        try:
            return [
                (source.id, source.file_path)
                for source in db.query(Source).all()
                if str(source.file_path or "").lower().endswith(".json")
            ]
        finally:
            db.close()

    def load(self) -> None:
        start = time.perf_counter()
        references = {}
        dates = {}
        answered_by = {}
        files = 0

        try:
            sources = self._json_sources()
        except Exception as error:
            print(
                f"[REFERENCES] Could not read sources: {error}",
                flush=True,
            )
            sources = []

        for source_id, file_path in sources:
            path = Path(file_path)
            if not path.is_absolute():
                path = BASE_DIR / path
            try:
                with path.open("r", encoding="utf-8-sig") as file:
                    data = json.load(file)
            except Exception as error:
                print(
                    f"[REFERENCES] Skipped source {source_id}: {error}",
                    flush=True,
                )
                continue

            if isinstance(data, dict):
                data = data.get("records")
            if not isinstance(data, list):
                continue

            files += 1
            for record in data:
                if not isinstance(record, dict):
                    continue
                record_id = _clean(record.get("id"))
                record_date = _clean(record.get("date"))
                if record_id and record_date:
                    dates[(str(source_id), record_id)] = record_date
                record_scholar = _clean(record.get("answered_by"))
                if record_id and record_scholar:
                    answered_by[(str(source_id), record_id)] = record_scholar
                record_references = self._references_of(record)
                if record_id and record_references:
                    references[(str(source_id), record_id)] = (
                        record_references
                    )

        with self._lock:
            self._references = references
            self._dates = dates
            self._answered_by = answered_by
            self._loaded = True

        print(
            f"[REFERENCES] Loaded references for {len(references)} "
            f"records, dates for {len(dates)} and scholars for "
            f"{len(answered_by)} records from "
            f"{files} JSON sources in "
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )

    def get(self, source_id, record_id) -> list[str]:
        if not self._loaded:
            self.load()
        return list(
            self._references.get(
                (str(source_id), _clean(str(record_id or ""))),
                [],
            )
        )

    def date(self, source_id, record_id) -> str:
        """The record's fatwa date from its JSON source ("" if none)."""
        if not self._loaded:
            self.load()
        return self._dates.get(
            (str(source_id), _clean(str(record_id or ""))),
            "",
        )

    def answered_by(self, source_id, record_id) -> str:
        """The scholar who answered the record ("" if none)."""
        if not self._loaded:
            self.load()
        return self._answered_by.get(
            (str(source_id), _clean(str(record_id or ""))),
            "",
        )


record_references = RecordReferences()
