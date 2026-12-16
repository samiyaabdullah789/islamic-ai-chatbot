import re
import time
from app.rag.retriever import rag_retriever
from app.rag.reranker import rag_reranker
from app.llm.client import ollama_client
from app.rag.steps.text_utils import TextUtilsMixin
from app.rag.steps.query import QueryMixin
from app.rag.steps.records import RecordsMixin
from app.rag.steps.evidence import EvidenceMixin
from app.rag.steps.selection import SelectionMixin
from app.rag.steps.validation import ValidationMixin
from app.rag.steps.madhhab import MadhhabMixin
from app.rag.steps.assembly import AssemblyMixin
from app.rag.steps.prompts import PromptsMixin
from app.rag.steps.translation import TranslationMixin


class RAGPipeline(
    TextUtilsMixin,
    QueryMixin,
    RecordsMixin,
    EvidenceMixin,
    SelectionMixin,
    ValidationMixin,
    MadhhabMixin,
    AssemblyMixin,
    PromptsMixin,
    TranslationMixin,
):
    MAX_PASSAGES = 5
    EVIDENCE_CANDIDATE_POOL = 12
    MAX_CLAIMS = 10
    MAX_CLAIM_CHARS = 700
    RETRIEVAL_LIMIT = 40
    MAX_CONTEXT_CHARS_PER_PASSAGE = 3000
    # A JSON source record can be stored as several overlapping chunks
    # with IDs "source-{source_id}-chunk-{record}-{part}". Bukhari hadith
    # IDs (source-1-v..-b..-h..) and PDF chunk IDs (source-N-chunk-K) do
    # not match, so those documents are never changed.
    RECORD_CHUNK_ID = re.compile(r"^source-(\d+)-chunk-(\d+)-(\d+)$")
    # Answer characters kept per merged record: about one ingestion
    # chunk plus its overlap, so the generation prompt does not grow.
    RECORD_ANSWER_CHARS = 1500
    # Look this far back for the start of the sentence the best chunk
    # begins in (chunks usually start mid-sentence because of overlap).
    RECORD_SENTENCE_LOOKBACK = 400
    # Shortest overlap accepted when joining neighbouring chunks.
    RECORD_MIN_OVERLAP = 20
    RECORD_MAX_OVERLAP = 400
    # Source text shown to the verifier per cited passage.
    VERIFIER_PASSAGE_CHARS = 3000
    # Uncited Q&A passages shown to the verifier only to catch a claim
    # that another supplied fatwa contradicts.
    VERIFIER_CONTEXT_CHARS = 1200
    LEGAL_STATUS_ANSWER = re.compile(
        r"\b(?:wajib|fard|farz|obligat\w*|mandatory|compulsory|required|"
        r"necessary|must|sunnah?|sunnat|recommended|mandub|mustahab|"
        r"optional|voluntary|nafl|nafila|permissible|impermissible|"
        r"permitted|allowed|halal|haram|forbidden|prohibited|makruh|"
        r"disliked|lawful|unlawful|valid|invalid|cannot|can not|may not|"
        r"not\s+(?:obligatory|wajib|required|necessary)|sinful|"
        r"(?:not|no)\s+(?:a\s+)?sin|assisting\s+in\s+sin|nothing\s+wrong|"
        r"no\s+harm|no\s+problem|blameworthy|praiseworthy)\b",
        re.I,
    )
    # If fewer than this share of the generated claims survive
    # quote validation and verification, the whole answer is
    # rejected instead of returning a thin partial answer.
    MIN_KEPT_RATIO = 0.5
    # Detailed debugging for development only
    DEBUG_LOGGING = True
    ALLOWED_MADHHABS = {
        "Hanafi",
        "Shafi'i",
        "Maliki",
        "Hanbali",
    }
    MISSING_MESSAGE = (
        "I couldn't find sufficient evidence "
        "in the available sources."
    )
    INVALID_MESSAGE = (
        "I couldn't verify a reliable "
        "source-based answer."
    )
    # The refusals in the question's language (the API, run_eval and
    # urdu_check compare answers with REFUSAL_MESSAGES).
    LOCALIZED_REFUSALS = {
        "urdu": {
            MISSING_MESSAGE: "دستیاب ذرائع میں اس سوال کا کافی ثبوت نہیں ملا۔",
            INVALID_MESSAGE: "اس سوال کا ذرائع پر مبنی قابلِ اعتماد جواب تصدیق نہیں ہو سکا۔",
        },
        "roman_urdu": {
            MISSING_MESSAGE: "Maujooda sources mein is sawal ka kaafi saboot nahi mila.",
            INVALID_MESSAGE: "Is sawal ka sources par mabni qabil-e-aitmaad jawab tasdeeq nahi ho saka.",
        },
    }
    REFUSAL_MESSAGES = frozenset(
        [MISSING_MESSAGE, INVALID_MESSAGE]
        + [text for messages in LOCALIZED_REFUSALS.values() for text in messages.values()]
    )

    async def generate(
        self,
        question: str,
        conversation_history: list[dict[str, str]],
        madhhab: str | None = None,
        _retry_mode: bool = False,
        _previous_attempt: dict | None = None,
    ) -> str:
        answer = await self._generate(
            question, conversation_history, madhhab, _retry_mode, _previous_attempt
        )
        if _retry_mode:
            return answer
        # A refusal goes out in the question's language, like an answer.
        language = self._detect_language(str(question).strip())
        return self.LOCALIZED_REFUSALS.get(language, {}).get(answer, answer)

    async def _generate(
        self,
        question: str,
        conversation_history: list[dict[str, str]],
        madhhab: str | None = None,
        _retry_mode: bool = False,
        _previous_attempt: dict | None = None,
    ) -> str:
        pipeline_start = time.perf_counter()
        question = question.strip()
        response_language = self._detect_language(question)
        if not question:
            return self.MISSING_MESSAGE
        if (
            madhhab is not None
            and madhhab not in self.ALLOWED_MADHHABS
        ):
            raise ValueError("Unsupported Madhhab")
        print(
            f"[RAG] Selected Madhhab: "
            f"{madhhab or 'General'}",
            flush=True,
        )
        retrieval_query = (
            await self._build_retrieval_query(
                question,
                conversation_history,
            )
        )
        print(
            f"[RAG] Retrieval query: {retrieval_query}",
            flush=True,
        )
        general_question = (
            rag_retriever.is_clearly_general_question(
                retrieval_query
            )
        )
        print(
            "[RAG] Question classification: "
            + (
                "Clearly general"
                if general_question
                else "Not confirmed general"
            ),
            flush=True,
        )
        start = time.perf_counter()
        documents, definition_topic = await self._retrieve_with_definition_expansion(
            retrieval_query, madhhab, general_question, _retry_mode
        )
        print(
            "[TIMING] ChromaDB retrieval: "
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )
        if not documents:
            return self._refuse(
                "no documents retrieved",
                self.MISSING_MESSAGE,
            )
        documents = self._consolidate_record_chunks(documents)
        self._log_documents(
            "Retrieved candidates (before rerank)",
            documents,
            self.RETRIEVAL_LIMIT,
        )
        start = time.perf_counter()
        madhhab_policy = self._madhhab_policy_active(madhhab, general_question)
        exact_records = self._exact_question_records(retrieval_query, documents)
        documents = await rag_reranker.rerank(
            retrieval_query,
            documents,
            # With a madhhab selected, rank a wider pool so the selected
            # school's record can be kept even if it ranks below 12.
            limit=(
                self.EVIDENCE_CANDIDATE_POOL * 2
                if madhhab_policy
                else self.EVIDENCE_CANDIDATE_POOL
            ),
        )
        documents = self._prioritize_direct_evidence(retrieval_query, documents)
        if exact_records:
            # Fix 5: the reranker can rank a record asking exactly the
            # user's question below the top 12 (rank 14 for "Does bleeding
            # break wudu?"). Keep it and put it first.
            ranked_ids = [str(d.get("id") or "") for d in documents]
            for document in exact_records:
                doc_id = str(document.get("id") or "")
                where = (
                    f"rank {ranked_ids.index(doc_id) + 1}"
                    if doc_id in ranked_ids else "below the cut"
                )
                print(
                    f"[RAG EXACT] Record asks the same question ({where}): "
                    f"{doc_id}",
                    flush=True,
                )
            documents = self._promote_documents(documents, exact_records)
        if madhhab_policy:
            documents = self._prioritize_selected_madhhab(
                self._reserve_selected_madhhab(
                    documents, madhhab, self.EVIDENCE_CANDIDATE_POOL
                ),
                madhhab,
            )
        if definition_topic:
            prepared = self._prepare_passages(documents)
            generic = [
                p["document"] for p in prepared
                if not self._is_subtype_only_passage(definition_topic, p)
            ]
            subtype = [
                p["document"] for p in prepared
                if self._is_subtype_only_passage(definition_topic, p)
            ]
            documents = (generic + subtype)[:self.EVIDENCE_CANDIDATE_POOL]
        print(
            "[TIMING] Reranking: "
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )
        if not documents:
            return self._refuse(
                "reranker returned nothing",
                self.MISSING_MESSAGE,
            )
        self._log_documents(
            "Reranked evidence candidates (before selection)",
            documents,
            self.EVIDENCE_CANDIDATE_POOL,
        )
        passages = self._prepare_passages(
            documents
        )
        if definition_topic:
            generic_passages = [
                passage for passage in passages
                if not self._is_subtype_only_passage(definition_topic, passage)
            ]
            if generic_passages:
                print(
                    f"[RAG SCOPE] Excluded {len(passages) - len(generic_passages)} "
                    "subtype-only passages from definition evidence",
                    flush=True,
                )
                passages = generic_passages
        if not passages:
            return self._refuse(
                "no usable passages",
                self.MISSING_MESSAGE,
            )
        all_passages_for_audit = list(passages)
        # Filter out passages that discuss the same words but do not
        # actually answer the question. This is a candidate filter, not
        # a substitute for quote validation and claim verification.
        primary_record_id = None
        if _retry_mode:
            print("[RAG RETRY] Using all reranked candidates for recovery", flush=True)
            excluded_ids = (_previous_attempt or {}).get("excluded_doc_ids") or set()
            if excluded_ids:
                before = len(passages)
                passages = [
                    p for p in passages
                    if str(p["document"].get("id") or "") not in excluded_ids
                ]
                print(
                    f"[RAG RETRY] Left out {before - len(passages)} record(s) "
                    "the first attempt showed to be wrong for this question",
                    flush=True,
                )
        else:
            candidate_count = len(passages)
            passages = await self._select_relevant_passages(
                retrieval_query, passages
            )
            if (
                passages
                # When selection fails or finds no primary it returns the
                # top reranked passages unchanged; that is not a choice.
                # S: every fatwa question, not only "wajib or sunnah?".
                and passages[0].get("selector_primary")
                and self._is_record_passage(passages[0])
            ):
                # The selector puts its primary passage first.
                primary_record_id = str(passages[0]["document"].get("id") or "")
        if passages:
            # Preserve at least one directly responsive source even if the
            # model's comparative selector incorrectly favored related topics.
            # This source is still only a candidate: every generated claim
            # must pass the existing quote and evidence verifiers.
            direct_candidates = [p for p in all_passages_for_audit
                if self._frequency_evidence_score(retrieval_query, p) > 0]
            if direct_candidates and not any(
                self._frequency_evidence_score(retrieval_query, p) > 0 for p in passages
            ):
                passages = [direct_candidates[0]] + passages[:self.MAX_PASSAGES - 1]
                print("[RAG PRIORITY] Restored direct frequency evidence after selection", flush=True)
        if not passages:
            if not _retry_mode:
                print("[RAG RETRY] Evidence selection failed; retrying", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record("no passage passed comparative evidence selection", self.MISSING_MESSAGE),
                )
            return self._refuse(
                "no passage passed comparative evidence selection",
                self.MISSING_MESSAGE,
            )
        # A broad definition question needs candidate coverage beyond a
        # named subtype. Extract content terms rather than using the final
        # word (which may be "Islam", "religion", etc.). These passages
        # are still subject to evidence, scope, and relevance verification.
        if not definition_topic and re.match(r"(?i)^\s*(?:what is|what are|define|explain|describe)\b", retrieval_query):
            stopwords = {
                "what", "which", "where", "when", "about", "islam", "islamic",
                "religion", "meaning", "definition", "please", "explain",
                "describe", "define", "does", "have", "that", "this", "from",
                "with", "into", "there", "their", "your", "give", "tell",
            }
            topics = [word for word in re.findall(r"[a-z]{4,}", retrieval_query.casefold())
                      if word not in stopwords]
            selected_ids = {p["source_index"] for p in passages}
            extras = []
            for candidate in all_passages_for_audit:
                if candidate["source_index"] in selected_ids:
                    continue
                answer_text = candidate["source_answer"].casefold()
                if not any(re.search(r"\b" + re.escape(term) + r"\b", answer_text)
                           for term in topics):
                    continue
                if self._is_record_passage(candidate) and re.search(
                    r"\b(?:reward|punishment|penalty|ruling|virtue|benefit|status|wisdom)s?\b",
                    retrieval_query, re.I,
                ):
                    # AB: "What is the reward of telling the truth?" is not a
                    # definition question. Adding fatwa records here pushed the
                    # hadith the selector chose out of the answer.
                    continue
                extras.append(candidate)
                if len(extras) >= 3:
                    break
            if extras:
                print(
                    f"[RAG SELECT] Additional definition candidates: "
                    f"{[p['source_index'] for p in extras]}", flush=True,
                )
                passages.extend(extras)
        if _retry_mode and (_previous_attempt or {}).get("primary_record_id"):
            # Retry after an answer that left out the main ruling: keep
            # requiring it (and putting it first) if that record is present.
            carried = _previous_attempt["primary_record_id"]
            if any(str(p["document"].get("id") or "") == carried for p in passages[:self.MAX_PASSAGES]):
                primary_record_id = carried
        # Keep a wider candidate pool for evidence comparison, but do not
        # enlarge the generation prompt beyond the established passage limit.
        # Every selected claim still passes exact-quote verification and audit.
        if len(passages) > self.MAX_PASSAGES:
            print(
                f"[RAG SELECT] Limiting generation evidence from "
                f"{len(passages)} to {self.MAX_PASSAGES} passages",
                flush=True,
            )
            passages = passages[:self.MAX_PASSAGES]
        self._log_documents(
            "Final passages sent to generation",
            [p["document"] for p in passages],
            self.MAX_PASSAGES,
        )
        if (
            _retry_mode
            and _previous_attempt
            and _previous_attempt.get("passage_ids") == self._passage_ids(passages)
            # This retry uses a different prompt (it names the passage that
            # holds the main ruling), so the same evidence is not a repeat.
            and not primary_record_id
        ):
            # Same evidence, same question and the same prompt: the model
            # would fail exactly as before. Return the first attempt's
            # outcome instead of spending more LLM calls.
            return self._refuse(
                "retry would reuse identical evidence after: "
                f"{_previous_attempt.get('stage')}",
                _previous_attempt.get("message") or self.MISSING_MESSAGE,
            )
        source_context_parts = []
        for passage in passages:
            metadata = passage["metadata"]
            source_context_parts.append(
                f"PASSAGE {passage['source_index']}\n"
                f"Source: "
                f"{metadata.get('source_name', 'Unknown')}\n"
                f"Source ID: "
                f"{metadata.get('source_id', 'Unknown')}\n"
                f"Madhhab: "
                f"{metadata.get('madhhab') or 'Not specified'}\n"
                f"Content:\n{passage['content']}"
            )
        source_context = "\n\n".join(
            source_context_parts
        )
        evidence_catalog, evidence_text = self._build_evidence_catalog(passages)
        record_mode = any(self._is_record_passage(p) for p in passages)
        system_prompt = self._build_system_prompt(
            source_context,
            madhhab,
            general_question,
        )
        system_prompt += (
            "\n\nEVIDENCE CATALOG RULE:\n"
            "Use evidence_id from the exact source-owned evidence catalog below. "
            "Never invent an evidence ID. Each claim must contain text, "
            "source_index and evidence_id. Do not include a quote field. "
            "Do not combine separate evidence spans into one claim. "
            "For numbered lists use the ID of each numbered item. "
            "The system will resolve the source quotation itself. "
            "For generic questions, distinguish named subtypes and special cases. "
            "If no evidence directly answers, return an empty claims list.\n"
            f"EVIDENCE CATALOG:\n{evidence_text}\n"
            'Example output: {"claims":[{"text":"A source-supported statement.",'
            '"source_index":0,"evidence_id":"P0E1"}]} '
            "Use actual IDs and indexes from the catalog, not example values."
        )
        if record_mode:
            system_prompt += (
                "\n\nFATWA Q&A RULES:\n"
                "Each Q&A passage answers another person's question. Use a "
                "passage's ruling only when its source question matches the "
                "user's act, situation, and the person or relationship "
                "involved (giving to one's own parents is not the same as a "
                "wife giving to her in-laws). "
                "Write each claim for the user's own situation; do not copy "
                "the original asker's details such as 'she' or 'your wife'. "
                "When passages give different scholars' or schools' "
                "positions, give each position in its own claim and keep its "
                "attribution (for example 'According to Abu Yusuf and "
                "Muhammad, ...'). "
                "For a question about legal status, state the status in the "
                "passage's own terms (obligatory, wajib, sunna, permissible, "
                "not permissible).\n"
                "COMPLETE ANSWER: from the passage whose source question "
                "matches the user's question, give (1) the ruling, (2) the "
                "reason the passage gives for it, and (3) any condition, "
                "exception or limit it states (for example 'while "
                "travelling', 'only if ...', 'unless ...'), each as its own "
                "claim with its own evidence_id. Never drop a condition that "
                "limits the ruling. Each claim must be a full sentence that "
                "names the act it is about. Use at most 4 claims per passage.\n"
            )
            required = next(
                (
                    p["source_index"] for p in passages
                    if primary_record_id
                    and str(p["document"].get("id") or "") == primary_record_id
                ),
                None,
            )
            if required is not None:
                system_prompt += (
                    f"MAIN RECORD: PASSAGE {required} was selected as the main "
                    "ruling for this question. Include at least one claim taken "
                    f"from PASSAGE {required} if its source question matches the "
                    "user's act and the person involved; otherwise do not use it. "
                    "Then add other positions if present.\n"
                )
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": (
                    f"Original question: {question}\n"
                    f"Resolved question: {retrieval_query}\n"
                    "Answer this exact question using "
                    "only the available source passages."
                ),
            },
        ]
        start = time.perf_counter()
        raw_response = await ollama_client.generate(
            messages,
            json_mode=True,
            task="answer",
        )
        print(
            "[TIMING] English answer generation: "
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )
        if self.DEBUG_LOGGING:
            print(
                "[RAG DEBUG] Raw generation output: "
                f"{str(raw_response)[:3000]}",
                flush=True,
            )
        try:
            result = self._parse_json(raw_response)
            raw_claims = result.get("claims")
            if not isinstance(raw_claims, list):
                raise ValueError("Missing or invalid claims list")
        except (ValueError, TypeError) as error:
            print(f"[RAG] Invalid generation output: {error}", flush=True)
            # Retry formatting only, with the SAME source evidence. This avoids
            # paying for a second retrieval/rerank and does not bypass checks.
            repair_messages = messages + [
                {"role": "assistant", "content": str(raw_response)[:3000]},
                {"role": "user", "content": (
                    "Your last response was not valid JSON with a claims array. "
                    "Regenerate using the SAME provided evidence catalog. "
                    "Return only a JSON object. Each claim requires text, "
                    "source_index, evidence_id. Do not invent new evidence. "
                    "If no supported answer can be formed, return "
                    "{\"claims\":[]}."
                )},
            ]
            try:
                repaired = await ollama_client.generate(
                    repair_messages, json_mode=True, task="answer"
                )
                result = self._parse_json(repaired)
                raw_claims = result.get("claims")
                if not isinstance(raw_claims, list):
                    raise ValueError("Missing or invalid claims list after retry")
                print("[RAG JSON] Recovery succeeded", flush=True)
            except (ValueError, TypeError) as recovery_error:
                print(f"[RAG JSON] Recovery failed: {recovery_error}", flush=True)
                return self._refuse("generation JSON invalid", self.INVALID_MESSAGE)
        if not raw_claims:
            if not _retry_mode:
                print("[RAG RETRY] No claims; trying alternate evidence", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record("model reported insufficient evidence", self.MISSING_MESSAGE, passages),
                )
            return self._refuse(
                "model reported insufficient evidence",
                self.MISSING_MESSAGE,
            )
        # The model may repeat identical claims in one JSON output.
        # Deduplicate exact equivalents, without merging distinct claims.
        seen_claims = set()
        unique_claims = []
        for item in raw_claims:
            if not isinstance(item, dict):
                unique_claims.append(item)
                continue
            key = (self._normalize_text(str(item.get("text", ""))),
                   str(item.get("source_index")), str(item.get("evidence_id")))
            if key in seen_claims:
                continue
            seen_claims.add(key)
            unique_claims.append(item)
        raw_claims = unique_claims
        generated_count = min(
            len(raw_claims),
            self.MAX_CLAIMS,
        )
        # The model sometimes calls the only selected passage index 0,
        # even when its original source index is different. Only remap
        # this unambiguous single-passage case. Quotes are still checked.
        if len(passages) == 1:
            actual_index = passages[0]["source_index"]
            if actual_index != 0:
                for claim in raw_claims:
                    if (
                        isinstance(claim, dict)
                        and type(claim.get("source_index")) is int
                        and claim["source_index"] == 0
                    ):
                        print(
                            f"[RAG INDEX] Remapping passage 0 to {actual_index}",
                            flush=True,
                        )
                        claim["source_index"] = actual_index
        added_condition_keys = set()
        if record_mode and primary_record_id and isinstance(raw_claims, list):
            added_conditions = self._missing_condition_claims(
                retrieval_query, raw_claims, passages,
                evidence_catalog, primary_record_id,
            )
            added_condition_keys = {
                self._normalize_text(item["text"]) for item in added_conditions
            }
            raw_claims = raw_claims + added_conditions
        verified_claims = self._validate_claims(
            raw_claims,
            passages,
            evidence_catalog=evidence_catalog,
        )
        rejected_evidence = (
            (_previous_attempt or {}).get("rejected_evidence") or set()
        )
        if _retry_mode and rejected_evidence and verified_claims:
            reused = [
                claim for claim in verified_claims
                if self._evidence_key(claim) in rejected_evidence
            ]
            if reused:
                print(
                    f"[RAG RETRY] Dropped {len(reused)} claim(s) reusing evidence "
                    "already judged not to answer the question",
                    flush=True,
                )
                verified_claims = [
                    claim for claim in verified_claims
                    if self._evidence_key(claim) not in rejected_evidence
                ]
                if not verified_claims:
                    return self._refuse(
                        "retry reused evidence already judged irrelevant",
                        self.MISSING_MESSAGE,
                    )
        if record_mode and verified_claims:
            scoped = []
            for number, claim in enumerate(verified_claims, start=1):
                if not self._is_record_passage(claim):
                    scoped.append(claim)
                    continue
                problem = self._record_claim_scope_problem(claim, retrieval_query)
                status = self._unquoted_status(claim)
                if status and not problem:
                    problem = f"claim says '{status}' but its cited quote does not"
                if problem:
                    print(f"[RAG SCOPE] Dropped claim {number}: {problem}", flush=True)
                else:
                    scoped.append(claim)
            verified_claims = scoped
            if primary_record_id and verified_claims:
                # The answer can be left with only the fallback ("If that
                # is not possible, it may be ... burned.") when the main
                # ruling claim was dropped above or never written.
                added_main = self._validate_claims(
                    self._missing_main_ruling_claim(
                        verified_claims, passages, evidence_catalog,
                        primary_record_id,
                    ),
                    passages,
                    evidence_catalog=evidence_catalog,
                )
                if added_main:
                    added_condition_keys |= {
                        self._normalize_text(str(item.get("quote") or ""))
                        for item in added_main
                    }
                    verified_claims = added_main + verified_claims
        print(
            f"[RAG] Claims with valid quotes: "
            f"{len(verified_claims)}/{generated_count}",
            flush=True,
        )
        if not verified_claims:
            if not _retry_mode:
                print("[RAG RETRY] No valid claims; trying alternate evidence", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record("no claim had a verifiable quote", self.INVALID_MESSAGE, passages),
                )
            return self._refuse(
                "no claim had a verifiable quote",
                self.INVALID_MESSAGE,
            )
        hadith_request = self._is_hadith_request(
            question
        )
        if hadith_request:
            first = verified_claims[0]
            full_text = str(
                first["document"].get("content", "")
            ).strip()
            # The reply is the full source text. The verifier then
            # mainly checks that this is the passage the user
            # asked about.
            verified_claims = [
                {
                    **first,
                    "text": full_text,
                    "quote": full_text,
                    "source_answer": full_text,
                }
            ]
            generated_count = 1
        check = await self._verify_claims(
            question=retrieval_query,
            original_question=question,
            claims=verified_claims,
            madhhab=madhhab,
            context_passages=passages if record_mode else None,
        )
        if check is None:
            return self._refuse(
                "verifier output invalid",
                self.INVALID_MESSAGE,
            )
        if check["contradicted"]:
            if record_mode and not _retry_mode:
                # Another supplied fatwa states the opposite ruling. Retry
                # once without the contradicted record instead of refusing
                # an answer the other record may give correctly.
                print("[RAG RETRY] Claim contradicted by another record; retrying without it", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record(
                        "verifier found a contradicted claim", self.INVALID_MESSAGE, passages,
                        check["contradicted_claims"], check["contradicted_claims"],
                    ),
                )
            return self._refuse(
                "verifier found a contradicted claim",
                self.INVALID_MESSAGE,
            )
        if not check["answers_question"]:
            if not _retry_mode:
                print("[RAG RETRY] Answer did not address question", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record("evidence does not answer the question", self.MISSING_MESSAGE, passages, check.get("irrelevant", [])),
                )
            return self._refuse(
                "evidence does not answer the question",
                self.MISSING_MESSAGE,
            )
        kept_claims = check["kept"]
        if not kept_claims:
            return self._refuse(
                "no claim supported by its source",
                self.INVALID_MESSAGE,
            )
        # Quote mismatches were already excluded by _validate_claims.
        # Measure verifier agreement among claims with verified source
        # quotes, rather than penalizing the answer a second time for
        # claims that were never sent to the verifier.
        valid_quote_count = len(verified_claims)
        supported_count = len(kept_claims)
        supported_ratio = supported_count / max(valid_quote_count, 1)
        print(
            f"[RAG] Validation summary: "
            f"generated={generated_count} | "
            f"valid_quotes={valid_quote_count} | "
            f"supported={supported_count} | "
            f"support_ratio={supported_ratio:.2f}",
            flush=True,
        )
        if supported_ratio < self.MIN_KEPT_RATIO:
            return self._refuse(
                "too many quote-valid claims failed evidence verification",
                self.INVALID_MESSAGE,
            )
        if not hadith_request and not self._answer_is_complete(
            retrieval_query, raw_claims, kept_claims
        ):
            if not _retry_mode:
                print("[RAG RETRY] Incomplete list; retrying with all candidates", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record("verified answer missing requested enumerated items", self.INVALID_MESSAGE, passages),
                )
            return self._refuse(
                "verified answer missing requested enumerated items",
                self.INVALID_MESSAGE,
            )
        if not self._direct_answer_shape_valid(retrieval_query, kept_claims):
            if not _retry_mode:
                print("[RAG RETRY] Missing directly requested answer shape", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record("answer type does not match question", self.INVALID_MESSAGE, passages),
                )
            return self._refuse("answer type does not match question", self.INVALID_MESSAGE)
        # A second, comparative relevance check sees every retrieved
        # passage, not only the passages cited by the answer.
        # Fatwa Q&A: audit against the passages the answer was built from.
        # With every candidate shown, the auditor confused the record that
        # answers the question with a record about a different relative.
        audit_result = await self._audit_answer_relevance(
            question=retrieval_query,
            claims=kept_claims,
            passages=passages if record_mode else all_passages_for_audit,
            record_mode=record_mode,
            original_question=question,
        )
        asked_relations = (
            self._asked_relationship_groups(retrieval_query) if record_mode else set()
        )
        if record_mode:
            # M: a verified claim that states the ruling for the person asked
            # about (or comes from the primary ruling record) is not removed
            # by the audit alone; the 8B auditor kept rejecting "zakat cannot
            # be given to your parents" for "Can I give zakat to my parents?".
            protected = [
                claim for claim in kept_claims
                if self._is_record_passage(claim)
                and (
                    (
                        self._states_ruling(claim["text"])
                        and asked_relations
                        and asked_relations & self._relationship_groups(claim["text"])
                    )
                    # W: the primary record's ruling, reason and conditions
                    # all passed the verifier; the audit alone cannot cut
                    # the reason or condition out of the answer.
                    or (primary_record_id and str(claim["document"].get("id") or "") == primary_record_id)
                )
                # A condition sentence the code added (not the model) is
                # dropped if the audit finds it irrelevant.
                and self._normalize_text(str(claim.get("quote") or "")) not in added_condition_keys
            ]
            if protected:
                audited = (
                    audit_result.get("claims", [])
                    if isinstance(audit_result, dict) and audit_result.get("answers_question")
                    else []
                )
                keep_ids = {id(c) for c in audited} | {id(c) for c in protected}
                merged = [c for c in kept_claims if id(c) in keep_ids]
                restored = len(merged) - len(audited)
                if restored > 0:
                    print(
                        f"[RAG AUDIT] Kept {restored} verified direct-ruling claim(s) the audit rejected",
                        flush=True,
                    )
                audit_result = {
                    "claims": merged,
                    "answers_question": True,
                    "sources_disagree": isinstance(audit_result, dict)
                    and audit_result.get("sources_disagree") is True,
                }
        if not isinstance(audit_result, dict) or not audit_result.get("answers_question"):
            if not _retry_mode:
                print("[RAG RETRY] Relevance audit failed; retrying", flush=True)
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record(
                        "independent relevance audit rejected the answer", self.INVALID_MESSAGE, passages,
                        # Fatwa Q&A: these claims already passed the verifier
                        # as supported and relevant. An audit-only rejection
                        # must not block that evidence on the retry.
                        [] if record_mode else (
                            [claim for claim in kept_claims if claim not in audit_result.get("claims", [])]
                            if isinstance(audit_result, dict) else []
                        ),
                    ),
                )
            return self._refuse(
                "independent relevance audit rejected the answer",
                self.INVALID_MESSAGE,
            )
        # Use only claims that passed both source verification and the
        # independent question-relevance audit. Citations follow the subset.
        kept_claims = audit_result["claims"]
        sources_disagree = audit_result.get("sources_disagree") is True
        if not hadith_request:
            before = len(kept_claims)
            kept_claims = self._deduplicate_claims(kept_claims)
            if len(kept_claims) != before:
                print(f"[RAG QUALITY] Semantic duplicates removed: {before - len(kept_claims)}", flush=True)
            for concern in self._quality_coverage_report(retrieval_query, kept_claims):
                print(f"[RAG QUALITY] Review needed: {concern}", flush=True)
        print(f"[RAG AUDIT] Relevant verified claims retained: {len(kept_claims)}", flush=True)
        if asked_relations:
            # N: drop claims about a different relationship only
            # (e.g. "distant relatives" when the question is about parents).
            other = [
                c for c in kept_claims
                if self._relationship_groups(c["text"])
                and not (asked_relations & self._relationship_groups(c["text"]))
            ]
            if other and len(other) < len(kept_claims):
                print(
                    f"[RAG INTENT] Dropped {len(other)} claim(s) about a different relationship",
                    flush=True,
                )
                kept_claims = [c for c in kept_claims if c not in other]
        if asked_relations and not (
            asked_relations
            & self._relationship_groups(" ".join(c["text"] for c in kept_claims))
        ):
            # "Can I give zakat to my parents?" answered with a ruling about
            # distant relatives: true, but not about the person asked about.
            print(
                "[RAG INTENT] Answer does not mention the relationship asked about: "
                + ", ".join(sorted(asked_relations)),
                flush=True,
            )
            if not _retry_mode:
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt=self._retry_record("answer is about a different relationship", self.INVALID_MESSAGE, passages),
                )
            return self._refuse("answer is about a different relationship", self.INVALID_MESSAGE)
        if primary_record_id and not any(
            str(claim["document"].get("id") or "") == primary_record_id
            for claim in kept_claims
        ):
            # "Is Witr wajib or sunnah?" answered only with a minority view
            # while the main ruling record was supplied. Retry once with
            # the wider candidate set.
            print(
                f"[RAG INTENT] Answer omits the primary record {primary_record_id}",
                flush=True,
            )
            if _retry_mode:
                # S2: the selector's choice can itself be wrong ("Can my wife
                # give zakat to my parents?" -> the record about one's OWN
                # parents). A retry answer that passed every check is kept,
                # with its school named, instead of being refused.
                print(
                    "[RAG INTENT] Retry also omits the primary record; keeping the verified answer",
                    flush=True,
                )
            else:
                return await self.generate(
                    question, conversation_history, madhhab, _retry_mode=True,
                    _previous_attempt={
                        **self._retry_record("answer omitted the primary ruling record", self.INVALID_MESSAGE, passages),
                        "primary_record_id": primary_record_id,
                    },
                )
        if not self._direct_answer_shape_valid(retrieval_query, kept_claims):
            return self._refuse("audit removed the requested answer", self.INVALID_MESSAGE)
        if not hadith_request and not self._answer_is_complete(
            retrieval_query, raw_claims, kept_claims
        ):
            return self._refuse(
                "relevance audit removed required list items",
                self.INVALID_MESSAGE,
            )
        if hadith_request:
            answer = kept_claims[0]["text"]
        else:
            if primary_record_id:
                # Main ruling first, other scholars' positions after it.
                kept_claims = sorted(
                    kept_claims,
                    key=lambda c: str(c["document"].get("id") or "") != primary_record_id,
                )
            if record_mode:
                kept_claims = self._direct_ruling_first(kept_claims, retrieval_query)
            madhhab_note = False
            differing_parts = None
            if self._madhhab_policy_active(madhhab, general_question):
                kept_claims, madhhab_note = self._apply_madhhab_policy(
                    kept_claims, madhhab
                )
            if record_mode:
                kept_claims = self._merge_fragment_claims(kept_claims)
                # Group each school's claims together, then name the school.
                order = []
                for claim in kept_claims:
                    school = self._record_school(claim)
                    if school not in order:
                        order.append(school)
                kept_claims = sorted(kept_claims, key=lambda c: order.index(self._record_school(c)))
                if self._is_fiqh_question(retrieval_query):
                    display_claims = self._attribute_madhhab(kept_claims, madhhab)
                else:
                    print("[RAG MADHHAB] Not a fiqh question: school names not added", flush=True)
                    display_claims = kept_claims
            else:
                display_claims = kept_claims
            answer = None
            if record_mode and sources_disagree:
                answer = self._assemble_differing_views(display_claims, retrieval_query)
                if answer:
                    differing_parts = self._differing_view_parts(
                        display_claims, retrieval_query
                    )
            if not answer:
                answer = self._assemble_answer(display_claims, question=retrieval_query)
            if not answer or self._is_incomplete_answer(answer):
                return self._refuse(
                    "assembled answer incomplete",
                    self.INVALID_MESSAGE,
                )
            if madhhab_note:
                answer += (
                    f"\n\nNote: The {madhhab} ruling on this was not "
                    "found in the available sources; the positions above "
                    "are from other schools."
                )
        # Clean PDF artifacts only in user-visible text, after verification.
        # Keep source evidence unchanged for quote matching and auditing.
        answer = self._clean_pdf_display_text(answer)
        # Translate only the verified answer, never the evidence or citations.
        # Translation is an LLM step, so multilingual wording still needs testing.
        if not hadith_request:
            views = None
            if (
                differing_parts
                and not madhhab_note
                and response_language in ("urdu", "roman_urdu")
            ):
                views = await self._translate_differing_views(
                    differing_parts, response_language
                )
            answer = views or await self._translate_verified_answer(
                answer, response_language
            )
        citations = list(
            dict.fromkeys(
                self._build_citation(
                    claim["document"]
                )
                for claim in kept_claims
                if not self._is_record_passage(claim)
            )
        )
        # Fatwa Q&A sources (SeekersGuidance etc.) are shown only as their
        # book references under "Sources"; the full citation with record
        # ID and link stays in the server log for review.
        citations += [
            citation
            for citation in dict.fromkeys(
                self._display_record_citation(claim["document"])
                for claim in kept_claims
                if self._is_record_passage(claim)
            )
            if citation not in citations
        ]
        hidden_sources = list(
            dict.fromkeys(
                self._build_citation(claim["document"])
                for claim in kept_claims
                if self._is_record_passage(claim)
            )
        )
        for source in hidden_sources:
            print(f"[RAG SOURCE] Full reference: {source}", flush=True)
        print(
            "[RAG] Verified evidence indexes: "
            f"{sorted({c['source_index'] for c in kept_claims})}",
            flush=True,
        )
        print(
            f"[RAG] Final answer: {answer}",
            flush=True,
        )
        print(
            "[TIMING] RAG pipeline total: "
            f"{time.perf_counter() - pipeline_start:.2f}s",
            flush=True,
        )
        if not citations:
            return answer
        return (
            answer
            + "\n\n"
            + "\n".join(citations)
        )


rag_pipeline = RAGPipeline()
