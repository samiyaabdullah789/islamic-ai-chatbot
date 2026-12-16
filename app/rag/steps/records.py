import re
import time
from app.rag.retriever import rag_retriever
from app.vector_store.chroma_store import chroma_store


class RecordsMixin:
    """Turn retrieved chunks into whole fatwa records and passages."""

    # Fix 5: a fatwa record whose own question is (almost) the user's
    # question. Synonyms share one key so "invalidate wudu (ablution)"
    # matches "break wudu".
    QUESTION_SYNONYMS = {
        "break": "break", "breaks": "break", "breaking": "break",
        "invalidate": "break", "invalidates": "break", "invalidating": "break",
        "nullify": "break", "nullifies": "break", "nullifying": "break",
        "spoil": "break", "spoils": "break", "void": "break",
        "wudu": "wudu", "wudhu": "wudu", "wuzu": "wudu", "ablution": "wudu",
        "menses": "menses", "menstruation": "menses", "menstruating": "menses",
        "menstrual": "menses", "period": "menses", "periods": "menses",
        "hayd": "menses", "haydh": "menses", "haid": "menses",
        "recite": "recite", "recites": "recite", "reciting": "recite",
        "recitation": "recite",
        "quran": "quran", "koran": "quran",
        "woman": "woman", "women": "woman", "female": "woman", "lady": "woman",
        "prayer": "prayer", "prayers": "prayer", "pray": "prayer",
        "salah": "prayer", "salat": "prayer", "namaz": "prayer",
        "fast": "fast", "fasting": "fast", "fasts": "fast", "roza": "fast",
        "bleeding": "bleed", "bleed": "bleed", "blood": "bleed",
        "travel": "travel", "travels": "travel", "travelling": "travel",
        "traveling": "travel", "traveller": "travel", "traveler": "travel",
        "travellers": "travel", "travelers": "travel",
        "journey": "travel", "trip": "travel",
        "shorten": "shorten", "shortening": "shorten", "qasr": "shorten",
    }
    QUESTION_FILLER = frozenset({
        "a", "an", "the", "is", "are", "was", "be", "it", "its", "of", "in",
        "on", "at", "to", "for", "by", "or", "and", "if", "do", "does", "did",
        "can", "could", "may", "might", "will", "would", "should", "shall",
        "i", "my", "me", "we", "our", "you", "your", "one", "ones", "someone",
        "person", "what", "when", "how", "why", "which", "who", "during",
        "while", "whilst", "with", "without", "from", "about", "this", "that",
        "permissible", "permitted", "allowed", "allow", "okay", "ok", "valid",
        "halal", "haram", "ruling", "islam", "islamic", "state", "her", "his",
        "she", "he", "they", "their", "any", "s", "ritual",
    })

    @classmethod
    def _question_keys(cls, text):
        """Content-word keys of the first question in a text."""
        text = str(text or "").casefold().replace("\u2019", "'")
        first = re.split(r"\?", text, maxsplit=1)[0]
        keys = set()
        for word in re.findall(r"[a-z']+", first):
            word = word.replace("'", "")
            if not word or word in cls.QUESTION_FILLER:
                continue
            key = cls.QUESTION_SYNONYMS.get(word)
            if key is None:
                key = word[:-1] if len(word) > 4 and word.endswith("s") else word
            keys.add(key)
        return keys

    @classmethod
    def _matches_record_question(cls, question, source_question):
        """True when the record's own question asks what the user asked:
        at most one extra word, and every user word present (one may be
        missing only when the user's question has 4 or more words).
        "When should I start shortening my prayers?" is not the same
        question as "Can I shorten my prayers when travelling?"."""
        asked = cls._question_keys(question)
        theirs = cls._question_keys(source_question)
        if len(asked) < 2 or not theirs:
            return False
        shared = asked & theirs
        missing_allowed = 1 if len(asked) >= 4 else 0
        # A two-word question ("What breaks wudu?") is general; a record
        # with one more word ("When does bleeding break wudu?") answers a
        # narrower question, so it is not the same question.
        extra_allowed = 1 if len(asked) >= 3 else 0
        return (
            len(asked - shared) <= missing_allowed
            and len(theirs - asked) <= extra_allowed
        )

    def _exact_question_records(self, question, documents, limit=2):
        """Fatwa records among the documents whose question matches the
        user's question, fewest extra words first."""
        found = []
        for rank, document in enumerate(documents):
            if not self._is_record_passage({"document": document}):
                continue
            source_question, _ = self._split_sections(document.get("content", ""))
            if self._matches_record_question(question, source_question):
                extra = len(self._question_keys(source_question) - self._question_keys(question))
                found.append((extra, rank, document))
        return [d for _, _, d in sorted(found, key=lambda x: (x[0], x[1]))][:limit]

    @staticmethod
    def _promote_documents(ranked, promoted):
        """Put promoted documents first; keep the list's length."""
        if not promoted:
            return ranked
        ids = {str(d.get("id") or "") for d in promoted}
        rest = [d for d in ranked if str(d.get("id") or "") not in ids]
        return (list(promoted) + rest)[:max(len(ranked), len(promoted))]

    def _prepare_passages(self, documents):
        passages = []
        for index, document in enumerate(documents):
            metadata = document.get("metadata") or {}
            content = str(
                document.get("content", "")
            ).strip()
            if not content:
                continue
            if (
                len(content)
                > self.MAX_CONTEXT_CHARS_PER_PASSAGE
            ):
                content = (
                    content[
                        :self.MAX_CONTEXT_CHARS_PER_PASSAGE
                    ]
                    .rsplit(" ", 1)[0]
                    + "..."
                )
            source_question, source_answer = (
                self._split_sections(content)
            )
            passages.append(
                {
                    "source_index": index,
                    "document": document,
                    "content": content,
                    "source_question": source_question,
                    "source_answer": source_answer,
                    "metadata": metadata,
                }
            )
        return passages

    @staticmethod
    def _is_subtype_only_passage(topic, passage):
        """Recognize when the topic occurs only as part of a named subtype."""
        text = str(passage.get("source_answer", ""))
        root = str(topic).casefold().strip()
        if not re.fullmatch(r"[a-z][a-z0-9 ]{1,60}", root):
            return False
        if " " in root:
            return False
        lowered = text.casefold()
        occurrences = list(re.finditer(r"\b" + re.escape(root) + r"\b", lowered))
        if not occurrences:
            return False
        return all(
            re.match(r"-(?:ul|al|el|e|i)-?[a-z]+", lowered[m.end():])
            is not None for m in occurrences
        )

    @staticmethod
    def _record_answer_header(contents):
        """Return the shared 'Question: ...\nAnswer:' header of sibling chunks.

        Sibling chunks of one record all start with the same question
        header, so the header is the common prefix up to its last
        '\nAnswer:'. Returns None when no shared header is found.
        """
        prefix = contents[0]
        for content in contents[1:]:
            limit = min(len(prefix), len(content))
            index = 0
            while index < limit and prefix[index] == content[index]:
                index += 1
            prefix = prefix[:index]
        marker = prefix.rfind("\nAnswer:")
        if marker < 0 or not prefix.startswith("Question:"):
            return None
        return prefix[:marker + len("\nAnswer:")]

    @classmethod
    def _join_chunk_texts(cls, left, right):
        """Join two neighbouring answer chunks, removing their overlap.

        Returns the joined text and the offset where `right` starts.
        """
        longest = min(len(left), len(right), cls.RECORD_MAX_OVERLAP)
        for length in range(longest, cls.RECORD_MIN_OVERLAP - 1, -1):
            if left.endswith(right[:length]):
                return left + right[length:], len(left) - length
        # No overlap found: keep both texts, never drop content.
        return left + "\n\n" + right, len(left) + 2

    @classmethod
    def _record_window(cls, text, focus_start):
        """Cut a sentence-aligned window of the record around its best chunk."""
        start = 0
        if focus_start > 0:
            boundaries = [
                match.end()
                for match in re.finditer(r"[.!?]\s+|\n+", text[:focus_start])
            ]
            if (
                boundaries
                and focus_start - boundaries[-1] <= cls.RECORD_SENTENCE_LOOKBACK
            ):
                start = boundaries[-1]
            else:
                start = focus_start
        budget = cls.RECORD_ANSWER_CHARS
        if len(text) - start <= budget:
            return text[start:].strip()
        cut = text[start:start + budget]
        endings = [
            match.end()
            for match in re.finditer(r"[.!?](?=\s)|\n", cut)
        ]
        if endings and endings[-1] >= budget // 2:
            return cut[:endings[-1]].strip()
        return cut.rsplit(" ", 1)[0].strip() + "..."

    def _consolidate_record_chunks(self, documents):
        """Merge chunks of one JSON record into a single passage.

        Several chunks of the same record used to occupy separate passage
        slots, repeating the question and the 150-character overlap and
        producing duplicate claims. Each record now keeps one passage at
        the position of its best-ranked chunk: that chunk plus its direct
        neighbours, overlap removed, cut to RECORD_ANSWER_CHARS. Neighbours
        are read from ChromaDB (read-only). Documents whose IDs are not
        record chunks are returned unchanged and in the same order.
        """
        groups = {}
        order = []
        for document in documents:
            match = self.RECORD_CHUNK_ID.match(str(document.get("id") or ""))
            if not match:
                order.append(("document", document))
                continue
            key = (match.group(1), int(match.group(2)))
            part = int(match.group(3))
            group = groups.get(key)
            if group is None:
                group = groups[key] = {
                    "best": document,
                    "best_part": part,
                    "parts": {},
                    "retrieved": [],
                }
                order.append(("record", key))
            group["parts"].setdefault(part, document)
            group["retrieved"].append(document)
        if not groups:
            return documents
        wanted = []
        for (source_id, record), group in groups.items():
            for part in (group["best_part"] - 1, group["best_part"] + 1):
                if part >= 0 and part not in group["parts"]:
                    wanted.append(f"source-{source_id}-chunk-{record}-{part}")
        fetched = 0
        if wanted:
            try:
                found = chroma_store.collection.get(
                    ids=wanted,
                    include=["documents", "metadatas"],
                )
                ids = found.get("ids") or []
                contents = found.get("documents") or []
                metadatas = found.get("metadatas") or []
                for index, doc_id in enumerate(ids):
                    match = self.RECORD_CHUNK_ID.match(str(doc_id))
                    content = contents[index] if index < len(contents) else None
                    if not match or not str(content or "").strip():
                        continue
                    key = (match.group(1), int(match.group(2)))
                    if key not in groups:
                        continue
                    metadata = metadatas[index] if index < len(metadatas) else {}
                    groups[key]["parts"].setdefault(int(match.group(3)), {
                        "id": str(doc_id),
                        "content": str(content),
                        "metadata": metadata if isinstance(metadata, dict) else {},
                    })
                    fetched += 1
            except Exception as error:
                print(
                    "[RAG RECORDS] WARNING: could not read neighbouring chunks "
                    f"({type(error).__name__}: {error}); merging retrieved chunks only",
                    flush=True,
                )
        result = []
        merged_records = 0
        dropped_chunks = 0
        for kind, item in order:
            if kind == "document":
                result.append(item)
                continue
            group = groups[item]
            best = group["best"]
            best_part = group["best_part"]
            sequence = [best_part]
            if best_part - 1 in group["parts"]:
                sequence.insert(0, best_part - 1)
            if best_part + 1 in group["parts"]:
                sequence.append(best_part + 1)
            dropped_chunks += len(group["retrieved"]) - 1
            if len(sequence) == 1:
                # Nothing to merge: keep the chunk exactly as retrieved.
                result.append(best)
                continue
            contents = [str(group["parts"][part].get("content") or "") for part in sequence]
            header = self._record_answer_header(contents)
            if header is None:
                result.append(best)
                continue
            answers = [content[len(header):].strip() for content in contents]
            text = answers[0]
            focus_start = 0
            for position in range(1, len(answers)):
                text, offset = self._join_chunk_texts(text, answers[position])
                if sequence[position] == best_part:
                    focus_start = offset
            window = self._record_window(text, focus_start)
            if not window:
                result.append(best)
                continue
            distances = [
                d.get("distance") for d in group["retrieved"]
                if isinstance(d.get("distance"), (int, float))
                and not isinstance(d.get("distance"), bool)
            ]
            scores = [
                d.get("retrieval_score") for d in group["retrieved"]
                if isinstance(d.get("retrieval_score"), (int, float))
                and not isinstance(d.get("retrieval_score"), bool)
            ]
            source_id, record = item
            merged = {
                **best,
                "id": f"source-{source_id}-chunk-{record}-all",
                "content": f"{header} {window}",
                "metadata": {
                    **(best.get("metadata") or {}),
                    "record_index": record,
                    "chunk_parts": f"{sequence[0]}-{sequence[-1]}",
                },
            }
            if distances:
                merged["distance"] = min(distances)
            if scores:
                merged["retrieval_score"] = max(scores)
            result.append(merged)
            merged_records += 1
        print(
            f"[RAG RECORDS] {len(documents)} candidates -> {len(result)} | "
            f"records merged: {merged_records} | duplicate chunks removed: "
            f"{dropped_chunks} | neighbours read: {fetched}",
            flush=True,
        )
        return result

    async def _retrieve_with_definition_expansion(
        self, query, madhhab, general_question, retry_mode=False
    ):
        """Search alternate formulations and merge distinct indexed documents."""
        topic = self._definition_topic(query)
        search_queries = [query]
        if topic:
            # Topic-neutral expansion: never inject facts about a different
            # Islamic subject into the user's retrieval query.
            search_queries.append(f"{topic} meaning explanation")
            if retry_mode:
                search_queries.append(f"{topic} definition teachings")
        elif re.search(r"\bhow many times\b.*\bpray\b.*\b(?:day|daily|night|week)\b", query.casefold()):
            # Query reformulation only. No Islamic facts or answers inserted.
            # "how many times" otherwise retrieves night-prayer rakat counts.
            search_queries.append("number of obligatory daily prayers Muslims perform")
            search_queries.append("how many compulsory prayers are prescribed each day")
            if retry_mode:
                search_queries.append("daily required prayers total number")
        elif retry_mode:
            search_queries.append(f"{query} explanation evidence teachings")
        combined = {}
        for search_query in search_queries:
            start = time.perf_counter()
            results = await rag_retriever.retrieve(
                search_query,
                limit=self.RETRIEVAL_LIMIT,
                madhhab=madhhab,
                general_question=general_question,
            )
            print(
                f"[RAG EXPAND] query={search_query!r} | "
                f"candidates={len(results)} | "
                f"time={time.perf_counter() - start:.2f}s",
                flush=True,
            )
            for doc in results:
                key = str(doc.get("id") or "")
                if not key:
                    continue
                if key not in combined:
                    combined[key] = doc
        print(f"[RAG EXPAND] Unique candidates: {len(combined)}", flush=True)
        return list(combined.values()), topic

    @classmethod
    def _evidence_key(cls, claim):
        """Identify a claim's evidence by its document and exact source quote."""
        document = claim.get("document") or {}
        return (
            str(document.get("id") or ""),
            cls._normalize_text(str(claim.get("quote") or "")),
        )

    @staticmethod
    def _passage_ids(passages):
        return tuple(
            str((passage.get("document") or {}).get("id") or "")
            for passage in passages
        )

    @staticmethod
    def _is_record_passage(passage):
        """True for a fatwa Q&A record (it carries a record ID or URL).

        Bukhari hadith have neither, so every rule gated on this leaves
        the Bukhari pipeline and its regression prompts unchanged.
        """
        metadata = (
            passage.get("metadata")
            or (passage.get("document") or {}).get("metadata")
            or {}
        )
        return bool(
            str(metadata.get("record_id") or "").strip()
            or str(metadata.get("url") or "").strip()
        )

    @classmethod
    def _reserve_hadith(cls, documents, limit, reserve, log=True):
        """Keep the normal top `limit`, but make sure up to `reserve` of
        them are hadith (not fatwa records): the best-ranked hadith below
        the cut replace the lowest-ranked records.

        With all sources searched, a fatwa that quotes a hadith often
        outranks the hadith itself, so the hadith never reached evidence
        selection. Selection and every later check still decide whether
        a hadith is used.
        """
        top = list(documents[:limit])
        missing = reserve - sum(1 for d in top if not cls._is_record_passage(d))
        if missing <= 0:
            return top
        extra = [
            d for d in documents[limit:] if not cls._is_record_passage(d)
        ][:missing]
        for document in extra:
            for position in range(len(top) - 1, -1, -1):
                if cls._is_record_passage(top[position]):
                    del top[position]
                    top.append(document)
                    break
        if extra and log:
            print(
                f"[RAG HADITH] Kept {len(extra)} hadith ranked below {limit}",
                flush=True,
            )
        return top

    def _retry_record(self, stage, message, passages=None, rejected_claims=(), exclude_documents=()):
        """Summarise a failed first attempt so the retry cannot repeat it.

        passage_ids: the exact evidence sent to generation. A retry with
        the same evidence and the same prompt would fail the same way.
        rejected_evidence: quotes the verifier or the relevance audit
        judged NOT relevant to the question. A retry must not answer the
        question again from that same evidence, only reworded.
        """
        return {
            "stage": stage,
            "message": message,
            "passage_ids": self._passage_ids(passages) if passages else None,
            "rejected_evidence": {
                self._evidence_key(claim) for claim in rejected_claims
            },
            # Q&A records whose claims were contradicted by, or did not
            # fit, the question. The retry leaves these records out.
            "excluded_doc_ids": {
                str((claim.get("document") or {}).get("id") or "")
                for claim in exclude_documents
            } - {""},
        }
