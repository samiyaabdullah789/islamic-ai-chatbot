from difflib import SequenceMatcher
import re
import time
from app.llm.client import OllamaRequestError, ollama_client


class ValidationMixin:
    """Check generated claims: quotes, scope, verifier, relevance audit."""

    @staticmethod
    def _is_incomplete_answer(answer):
        answer = answer.strip()
        if not answer:
            return True
        # Clearly unfinished endings
        if answer.endswith(
            ("(", "[", ":", ",", ";", "-", "/")
        ):
            return True
        # Unclosed brackets
        if (
            answer.count("(") > answer.count(")")
            or answer.count("[") > answer.count("]")
        ):
            return True
        # Missing final punctuation alone
        # does not make an answer incomplete.
        return False
    @classmethod
    def _direct_answer_shape_valid(cls, question, claims):
        """Reject clearly non-responsive count/name answers after source verification.

        This is a generic *shape* check, not an answer database: it cannot
        establish that a count or name is true. Source verification still does.
        """
        q = " ".join(str(question or "").casefold().split())
        if not claims:
            return False
        texts = [str(item.get("text", "")).strip() for item in claims]
        words = r"\b(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
        if re.search(r"\b(?:how many|number of|how often)\b", q):
            # Require an explicit count of the requested kind of thing, not
            # a count of its subparts. Extract the requested noun phrase
            # generically from question wording, never from a facts table.
            count_phrase = re.search(
                r"\bhow many\s+(.+?)(?:\s+do\b|\s+does\b|\s+are\b|\s+is\b|\?|$)", q
            )
            subject_terms = []
            if count_phrase:
                subject_terms = [x for x in re.findall(r"[a-z]+", count_phrase.group(1))
                                 if x not in {"the", "a", "an", "daily", "obligatory", "compulsory", "each", "per"}]
            # For "how many times do people <verb> per day", "times" is
            # the frequency unit, not the subject. Require the number to
            # describe the requested action, never its internal units.
            frequency_pray = bool(re.search(
                r"\bhow many times\b.*\bpray\b.*\b(?:day|daily|night|week)\b", q
            ))
            if frequency_pray:
                for sentence in texts:
                    t = sentence.casefold()
                    if (re.search(r"\b(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:(?:daily|obligatory|compulsory|required|regular)\s+){0,3}prayers?\b", t)
                        or re.search(r"\b(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+times?\s+(?:a|per|each|every)\s+day\b", t)
                        or re.search(r"\bprayers?\b.{0,45}\b(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+times?\b", t)):
                        return True
                print("[RAG INTENT] Missing count of daily prayers (rather than rakats)", flush=True)
                return False
            subject = subject_terms[-1] if subject_terms else None
            if subject:
                roots = {subject, subject.rstrip("s")}
                hits = False
                for sentence in texts:
                    for root in roots:
                        if len(root) < 3:
                            continue
                        # A count may be followed by up to two adjectives.
                        pattern = rf"{words}\s+(?:[a-z-]+\s+){{0,2}}{re.escape(root)}s?\b"
                        if re.search(pattern, sentence.casefold()):
                            hits = True
                            break
                    if hits:
                        break
                if not hits:
                    print(f"[RAG INTENT] No count for requested unit: {subject}", flush=True)
                    return False
            elif not any(re.search(words, t, re.I) for t in texts):
                print("[RAG INTENT] Missing explicit numeric answer", flush=True)
                return False
            return True
        if re.search(r"\b(?:names? of|name the|what are the names|called what)\b", q):
            count = cls._requested_count(q)
            if count is not None:
                members = []
                for text in texts:
                    members.extend(cls._list_items_from_claim(text))
                numbered_quotes = set()
                for claim in claims:
                    match = re.match(r"^\s*(\d{1,2})[.)]\s+", str(claim.get("quote", "")))
                    if match:
                        numbered_quotes.add(int(match.group(1)))
                if len({cls._normalize_text(x) for x in members if x}) < count and not set(range(1, count + 1)).issubset(numbered_quotes):
                    print(f"[RAG INTENT] Requested {count} names, but no complete named list", flush=True)
                    return False
        if cls._is_legal_status_question(q) and not any(
            cls.LEGAL_STATUS_ANSWER.search(t) for t in texts
        ) and not any(
            # X: a fatwa record that gives its ruling without any status
            # word ("would not be considered assisting in sin") cannot be
            # quoted with one; the verified claim from it is the answer.
            cls._is_record_passage(claim)
            and not cls.LEGAL_STATUS_ANSWER.search(str(claim.get("source_answer") or ""))
            for claim in claims
        ):
            # "Is Witr wajib or sunnah?" answered with how Witr is prayed.
            print("[RAG INTENT] Legal-status question, but no claim states a legal status", flush=True)
            return False
        return True

    @staticmethod
    def _list_items_from_claim(text):
        """Extract explicit list members, not introductory sentences.

        Supports numbered lists and concise comma/and-separated names.
        It does not invent members or rely on domain-specific names.
        """
        text = " ".join(str(text).split()).strip()
        # A numbered list must use a visible enumerator, not words such as
        # 'first' appearing incidentally inside an explanation.
        numbered = re.findall(
            r"(?:^|\s)(?:[1-9]|10)[.)]\s+(.+?)(?=(?:\s+(?:[1-9]|10)[.)]\s+)|$)",
            text,
        )
        if numbered:
            return [part.strip(" .;:") for part in numbered if part.strip(" .;:")]
        # Only parse a sentence as a comma-separated list when it contains
        # at least three comma-separated parts. This avoids splitting prose.
        if text.count(",") >= 2:
            tail = text.split(":", 1)[-1].strip()
            # 'The five prayers are Fajr, ...' has a descriptive preamble.
            tail = re.sub(r"^.*?\b(?:are|include|comprise|consist of)\s+", "", tail, flags=re.I)
            tail = re.sub(r"\s*,?\s+and\s+", ", ", tail, flags=re.I)
            parts = [part.strip(" .;:") for part in tail.split(",")]
            if len(parts) >= 3 and all(parts):
                return parts
        return []

    def _answer_is_complete(self, question, generated, kept):
        """Check explicit lists without mistaking prose or claims for items.

        An answer with unverifiable or missing list members fails closed.
        """
        count = self._requested_count(question)
        if count is None:
            return True
        q = str(question).casefold()
        if not re.search(r"\b(?:what are|which are|list|name|enumerate|mention)\b", q):
            return True
        # Prefer exact numbered item labels from independently verified
        # source quotes. This is generic and does not encode list answers.
        # An introductory claim is not a list item; quotes such as
        # "1. ..." through "5. ..." are independently identifiable.
        numbered_by_source = {}
        for claim in kept:
            quote = str(claim.get("quote", ""))
            match = re.match(r"^\s*(\d{1,2})[.)]\s+\S", quote)
            if match:
                source_key = claim.get("source_index")
                numbered_by_source.setdefault(source_key, set()).add(int(match.group(1)))
                # V2: "1) Testifying ... 2) Establishing prayer 3) Giving
                # Zakat ..." is a whole list written on one line; count every
                # item marker inside the verified quote, not only the first.
                numbered_by_source[source_key].update(
                    int(n) for n in re.findall(r"(?:^|\s)(\d{1,2})[.)]\s+(?=[A-Za-z])", quote)
                )
        if numbered_by_source:
            expected = set(range(1, count + 1))
            if any(expected.issubset(numbers) for numbers in numbered_by_source.values()):
                return True
            found = sorted(set().union(*numbered_by_source.values()))
            print(
                f"[RAG COMPLETENESS] Expected numbered items "
                f"{sorted(expected)} from one source, found {found}",
                flush=True,
            )
            return False

        items = []
        for claim in kept:
            text = str(claim.get("text", ""))
            extracted = self._list_items_from_claim(text)
            if extracted:
                items.extend(extracted)
            elif not re.search(
                r"\b(?:there are|is based on|following|one of the|\d+\s+(?:items|principles|types|steps)\b)\b",
                text.casefold(),
            ):
                # A separately verified claim may itself be one list item.
                items.append(text.strip())
        distinct = {self._normalize_text(item) for item in items if self._normalize_text(item)}
        if len(distinct) < count:
            print(
                f"[RAG COMPLETENESS] Expected {count} list items, found {len(distinct)}",
                flush=True,
            )
            return False
        # Do not infer missing numbered items from incidental ordinal words.
        # The independent source verifier still checks each cited claim.
        return True

    def _validate_claims(
        self,
        claims,
        passages,
        evidence_catalog=None,
    ):
        """Keep only claims whose quote really appears in the
        answer section of the passage they cite. The quote is
        checked in code, never by the model."""
        if not isinstance(claims, list):
            return []
        passage_map = {
            item["source_index"]: item
            for item in passages
        }
        verified = []
        seen = set()
        for position, item in enumerate(
            claims[:self.MAX_CLAIMS]
        ):
            if not isinstance(item, dict):
                continue
            index = item.get("source_index")
            quote = item.get("quote")
            evidence_id = item.get("evidence_id")
            if evidence_catalog is not None:
                resolved = evidence_catalog.get(evidence_id) if isinstance(evidence_id, str) else None
                if resolved is not None:
                    # A valid ID can still name the wrong passage: the model
                    # sometimes copies a sentence from passage 1 but labels it
                    # P0E1 (numbering by position). If the claim does not
                    # match its cited span but matches another span closely,
                    # cite the span it was actually written from.
                    claim_words = set(re.findall(r"[a-z]+", str(item.get("text") or "").casefold()))
                    span_words = set(re.findall(r"[a-z]+", resolved[1].casefold()))
                    cited_score = len(claim_words & span_words) / len(claim_words) if claim_words else 1.0
                    cited_passage = passage_map.get(resolved[0])
                    if (
                        cited_score < 0.5
                        # Never move a claim off a hadith. A narration is a
                        # dialogue split into short sentences, so a correct
                        # paraphrase matches its one span poorly, while a
                        # fatwa quoting the same hadith matches well: "Who
                        # deserves the best treatment, my mother or my
                        # father?" lost its Bukhari citation this way. The
                        # verifier still sees the whole hadith.
                        and (cited_passage is None or self._is_record_passage(cited_passage))
                    ):
                        better = self._match_record_evidence(
                            item.get("text"), None, evidence_catalog, passage_map
                        )
                        if better is not None and better[2] != evidence_id:
                            print(
                                f"[RAG EVIDENCE] Claim {position}: text does not match "
                                f"{evidence_id} ({cited_score:.2f}); re-attributed to {better[2]}",
                                flush=True,
                            )
                            resolved = better[:2]
                if resolved is None:
                    resolved = self._match_record_evidence(
                        item.get("text"), index, evidence_catalog, passage_map
                    )
                    if resolved is not None:
                        print(
                            f"[RAG EVIDENCE] Claim {position}: invalid evidence ID "
                            f"{evidence_id!r}; matched claim text to {resolved[2]}",
                            flush=True,
                        )
                        resolved = resolved[:2]
                if resolved is None:
                    print(f"[RAG EVIDENCE] Claim {position}: invalid evidence ID", flush=True)
                    continue
                if resolved[0] != index:
                    # The evidence ID names its passage (P2E1 = passage 2).
                    # The model sometimes numbers passages by position
                    # instead; the ID is authoritative.
                    print(
                        f"[RAG EVIDENCE] Claim {position}: source_index {index} "
                        f"corrected to {resolved[0]} from {evidence_id}",
                        flush=True,
                    )
                    index = resolved[0]
                quote = resolved[1]
            text = item.get("text")
            if (
                type(index) is not int
                or index not in passage_map
                or not isinstance(quote, str)
                or not isinstance(text, str)
            ):
                print(
                    f"[RAG EVIDENCE] Claim {position}: "
                    "malformed fields",
                    flush=True,
                )
                continue
            text = " ".join(text.split())
            if not text or len(text) > self.MAX_CLAIM_CHARS:
                print(
                    f"[RAG EVIDENCE] Claim {position}: "
                    "empty or too long",
                    flush=True,
                )
                continue
            if self._is_incomplete_answer(text):
                print(
                    f"[RAG EVIDENCE] Claim {position}: "
                    "incomplete text",
                    flush=True,
                )
                continue
            passage = passage_map[index]
            normalized_quote = self._normalize_text(quote)
            normalized_answer = self._normalize_text(
                passage["source_answer"]
            )
            if len(normalized_quote.split()) < 5:
                expanded = self._expand_short_quote(
                    normalized_quote,
                    passage["source_answer"],
                )
                if expanded is None:
                    print(
                        f"[RAG EVIDENCE] Claim {position}: "
                        f"quote too short (passage {index})",
                        flush=True,
                    )
                    continue
                print(
                    f"[RAG EVIDENCE] Claim {position}: short "
                    f"quote expanded from source (passage {index})",
                    flush=True,
                )
                quote = expanded
                normalized_quote = self._normalize_text(
                    expanded
                )
            if (
                f" {normalized_quote} "
                not in f" {normalized_answer} "
            ):
                recovered = self._recover_list_item_quote(
                    quote, passage["source_answer"]
                )
                if recovered is None:
                    recovered = self._recover_source_quote(
                        quote, passage["source_answer"]
                    )
                if recovered is None:
                    print(
                        f"[RAG EVIDENCE] Claim {position}: "
                        f"quote mismatch, recovery rejected (passage {index})",
                        flush=True,
                    )
                    continue
                quote = recovered
                normalized_quote = self._normalize_text(recovered)
                print(
                    f"[RAG EVIDENCE] Claim {position}: "
                    f"recovered near-verbatim source quote (passage {index})",
                    flush=True,
                )
            # An evidence passage mentioning only a named subtype does not
            # prove that the parent category is an alias of that subtype.
            alias = re.search(r"\b(.+?)\s+is\s+(?:also\s+)?known\s+as\s+(.+?)(?:[.,;]|$)", text, re.I)
            if alias:
                category = self._normalize_text(alias.group(1)).split()
                subtype = self._normalize_text(alias.group(2)).split()
                if category and subtype and len(category) <= 7 and len(subtype) <= 7:
                    # A hyphenated extension of the category is a subtype,
                    # not proof of an alternate name for the broad concept.
                    parent = category[-1]
                    extended = re.search(r"\b" + re.escape(parent) + r"-(?:[a-z]+-)*[a-z]+\b", alias.group(2).casefold())
                    if extended:
                        print(f"[RAG SCOPE] Claim {position}: unsupported broad/subtype alias", flush=True)
                        continue
            scope_conflict = self._source_scope_conflict(
                text, passage["source_answer"]
            )
            if scope_conflict:
                print(
                    f"[RAG SCOPE] Claim {position}: generic claim based on "
                    f"qualified source term '{scope_conflict}'",
                    flush=True,
                )
                continue
            key = self._normalize_text(text)
            if key in seen:
                continue
            seen.add(key)
            verified.append(
                {
                    "text": text,
                    "source_index": index,
                    "quote": quote.strip(),
                    "document": passage["document"],
                    "source_question": passage["source_question"],
                    "source_answer": passage["source_answer"],
                }
            )
        return verified
    # The relevance audit's answer-type rules, also given to the verifier
    # so one LLM call can do both jobs (see RAG_SEPARATE_AUDIT).
    RELEVANCE_RULES = (
        "RELEVANCE RULES (for relevant and answers_question):\n"
        "- First identify the requested answer type: count, name, "
        "definition, ruling, list, explanation, or other.\n"
        "- For a how-many question, the claims must explicitly give the "
        "requested count for the requested subject. Numbers about a related "
        "activity or its subparts do not count.\n"
        "- For a who/which/when question, the claims must supply the "
        "requested identity or time.\n"
        "- For WHY/importance questions, a claim that merely tells someone "
        "to do the deed is NOT a reason. Require a stated reason, benefit, "
        "consequence or purpose.\n"
        "- For HOW questions, a story about someone is NOT a technique "
        "unless it gives usable advice.\n"
        "- A question asking for tafsir or explanation of a text is not "
        "answered by its virtues or rewards.\n"
        "- A broad category is NOT the same as one particular subtype.\n"
        "- For multi-part questions, each requested part must be addressed.\n"
        "- For a narrow factual question, one directly answering claim is "
        "enough. Do not require the whole source to be summarized.\n"
        "- For each claim ask: would removing it make the answer less "
        "useful? If no, set relevant to false.\n\n"
    )

    async def _verify_claims(
        self,
        question,
        original_question,
        claims,
        madhhab,
        context_passages=None,
    ):
        """Verify every claim separately against the passage it
        cites. Returns None if the verifier output is unusable,
        otherwise a dict with the supported claims, whether any
        claim was contradicted, and whether the supported claims
        answer the user's exact question."""
        cited_indexes = []
        for claim in claims:
            if claim["source_index"] not in cited_indexes:
                cited_indexes.append(claim["source_index"])
        passage_blocks = []
        for index in cited_indexes:
            first = next(
                claim
                for claim in claims
                if claim["source_index"] == index
            )
            metadata = (
                first["document"].get("metadata") or {}
            )
            source_answer = first["source_answer"]
            if len(source_answer) > self.VERIFIER_PASSAGE_CHARS:
                source_answer = (
                    source_answer[:self.VERIFIER_PASSAGE_CHARS]
                    + "..."
                )
            passage_blocks.append(
                f"PASSAGE {index}\n"
                f"Source Madhhab: "
                f"{metadata.get('madhhab') or 'Not specified'}\n"
                f"Source question: "
                f"{first['source_question'] or '(none)'}\n"
                f"Source answer: {source_answer}"
            )
        # Fatwa Q&A only: also show the uncited final passages, so a claim
        # that another supplied record contradicts is caught.
        context_blocks = []
        for passage in context_passages or []:
            if passage["source_index"] in cited_indexes:
                continue
            context_answer = passage["source_answer"]
            if len(context_answer) > self.VERIFIER_CONTEXT_CHARS:
                context_answer = (
                    context_answer[:self.VERIFIER_CONTEXT_CHARS] + "..."
                )
            context_blocks.append(
                f"PASSAGE {passage['source_index']} (context only; not cited)\n"
                f"Source Madhhab: "
                f"{passage['metadata'].get('madhhab') or 'Not specified'}\n"
                f"Source question: "
                f"{passage['source_question'] or '(none)'}\n"
                f"Source answer: {context_answer}"
            )
        passage_blocks.extend(context_blocks)
        claim_blocks = [
            (
                f"CLAIM {number} "
                f"(cites PASSAGE {claim['source_index']})\n"
                f"Claim: {claim['text']}\n"
                f"Cited quote: {claim['quote']}"
            )
            for number, claim in enumerate(claims, start=1)
        ]
        passages_text = "\n\n".join(passage_blocks)
        claims_text = "\n\n".join(claim_blocks)
        if self.DEBUG_LOGGING:
            print(
                "[RAG DEBUG] ===== Sent to verifier =====",
                flush=True,
            )
            print(passages_text, flush=True)
            print(claims_text, flush=True)
        # Two or more different fatwa records cited: also ask whether they
        # give conflicting rulings (this used to be the audit's job).
        multi_record = context_passages is not None and len({
            str((claim.get("document") or {}).get("id") or "")
            for claim in claims
        }) > 1
        verifier_system = (
            "You are a strict evidence verification assistant.\n"
            "You are NOT answering the Islamic question.\n"
            "For each numbered CLAIM, decide whether the source "
            "passage it cites supports it.\n\n"
            "RULES:\n"
            "1. Use only the supplied passages. Do not use your "
            "pretrained Islamic knowledge.\n"
            "2. Judge every claim separately. A claim is "
            "supported only if the cited quote or the text of "
            "the passage it cites states it directly. It does "
            "not need to appear in any other passage. A quote "
            "being an exact substring is NOT proof that the "
            "claim's interpretation is correct.\n"
            "3. Different passages may mention different "
            "examples of the same category. Combining "
            "individually supported examples is allowed. Do not "
            "mark a claim unsupported because another passage "
            "lists different examples, and do not treat "
            "different non-exhaustive lists as a conflict.\n"
            "4. A related topic is NOT support. Do not infer a "
            "ruling from a mere mention of the subject.\n"
            "5. Do not confuse permissible, recommended, "
            "obligatory, disliked, and prohibited. A claim that "
            "states a stronger or weaker degree than the "
            "passage is NOT supported.\n"
            "6. A claim that adds background facts, reasons, "
            "rulings, or context that its passage does not "
            "state is \"unsupported\".\n"
            "7. A claim that reverses or changes the meaning of "
            "a passage, or contradicts any supplied passage, is "
            "\"contradicted\".\n"
            "8. If a Madhhab is selected, a ruling claim must "
            "come from a passage for that Madhhab.\n"
            "9. Check attribution and scope: a narrator's "
            "story, a prophetic response, and a quoted Quranic "
            "verse must not be conflated. Preserve negation, "
            "modality, subject, and conditions exactly.\n"
            "10. When unsure whether the passage states the "
            "claim, mark it \"unsupported\".\n\n"
            + (
                "11. Passages marked \"context only\" are cited by no "
                "claim. Use them only to detect contradictions: a claim is "
                "\"contradicted\" if a context passage clearly states the "
                "opposite ruling for the same act, the same situation and "
                "the same kind of person. A position attributed to a "
                "different scholar or school, or a ruling about a "
                "different situation, is a difference of opinion, not a "
                "contradiction.\n"
                "12. Each passage answers another person's question. "
                "Check whose situation the cited passage rules on. If its "
                "source question concerns a different person or "
                "relationship than the user's question (for example, a "
                "wife giving zakat to her in-laws, when the user asks "
                "about giving to their own parents), a claim applying "
                "that ruling to the user is \"unsupported\" and its "
                "relevant value is false.\n\n"
                if context_blocks or context_passages else ""
            )
            + "ALSO decide \"answers_question\": true only if the "
            "supported and relevant claims, taken together, directly address "
            "the user's exact question. A passage about a "
            "different event, a different subject, or only a "
            "related topic does not answer it.\n\n"
            "For EACH claim also return relevant: true ONLY when "
            "that individual claim directly helps answer the USER "
            "QUESTION. A claim can be supported but irrelevant. "
            "A source may contain multiple separate teachings: a claim "
            "about a different subject in the same hadith is not "
            "automatically relevant to the user's question. "
            "Do not count unrelated prayer, travel, or other "
            "subject matter merely because a shared word appears. "
            "When unsure, set relevant to false.\n\n"
            + self.RELEVANCE_RULES
            + (
                "Also set sources_disagree=true only when two different "
                "passages give opposite or conflicting rulings on the exact "
                "question (e.g. one says improper, the other permitted); "
                "otherwise false.\n\n"
                if multi_record else ""
            )
            + "Return JSON only, in this exact shape:\n"
            + (
                '{"claims":[{"id":1,"verdict":"supported",'
                '"relevant":true}],"answers_question":true,'
                '"sources_disagree":false}\n'
                if multi_record else
                '{"claims":[{"id":1,"verdict":"supported",'
                '"relevant":true}],"answers_question":true}\n'
            )
            + "Valid verdicts: supported, unsupported, contradicted."
        )
        question_line = question
        if (
            original_question
            and original_question.strip() != question.strip()
        ):
            question_line = (
                f"{question}\n"
                f"(Original wording: {original_question})"
            )
        madhhab_line = madhhab or 'General'
        if context_passages is not None and (
            not madhhab or str(madhhab).casefold() == "general"
        ):
            # "General" is not a school. Without this, the verifier read
            # rule 8 as "a Hanafi passage cannot answer a General question"
            # and rejected a correct Hanafi ruling.
            madhhab_line = (
                "None selected. Passages from any madhhab are acceptable; "
                "rule 8 does not apply."
            )
        verifier_user = (
            f"USER QUESTION:\n{question_line}\n\n"
            f"SELECTED MADHHAB:\n{madhhab_line}\n\n"
            f"SOURCE PASSAGES:\n{passages_text}\n\n"
            f"CLAIMS TO VERIFY:\n{claims_text}\n\n"
            "Verify each claim separately and return the JSON."
        )
        start = time.perf_counter()
        raw = await ollama_client.generate(
            [
                {
                    "role": "system",
                    "content": verifier_system,
                },
                {
                    "role": "user",
                    "content": verifier_user,
                },
            ],
            json_mode=True,
            task="verify",
        )
        print(
            "[TIMING] Evidence verification: "
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )
        try:
            result = self._parse_json(raw)
        except (ValueError, TypeError) as error:
            print(
                "[RAG VERIFY] Invalid verifier output: "
                f"{error}",
                flush=True,
            )
            return None
        entries = result.get("claims")
        if not isinstance(entries, list):
            print(
                "[RAG VERIFY] Verifier output has no claims list",
                flush=True,
            )
            return None
        verdicts = {}
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("id")
            if isinstance(raw_id, str) and raw_id.strip().isdigit():
                raw_id = int(raw_id.strip())
            if type(raw_id) is not int:
                continue
            verdict = str(
                entry.get("verdict", "")
            ).strip().casefold()
            if raw_id in verdicts:
                print(
                    f"[RAG VERIFY] Duplicate claim ID: {raw_id}",
                    flush=True,
                )
                return None
            relevant = entry.get("relevant")
            if type(relevant) is not bool:
                print(
                    f"[RAG VERIFY] Missing relevance for claim {raw_id}",
                    flush=True,
                )
                return None
            verdicts[raw_id] = (verdict, relevant)
            print(
                f"[RAG VERIFY] Claim {raw_id}: {verdict} | relevant={relevant}",
                flush=True,
            )
        # Ignore verdicts for nonexistent claim IDs and fail closed
        # when the verifier omits or duplicates a claim.
        expected_ids = set(range(1, len(claims) + 1))
        if set(verdicts) != expected_ids:
            print(
                "[RAG VERIFY] Missing or unexpected claim IDs",
                flush=True,
            )
            return None
        valid_verdicts = {
            "supported", "unsupported", "contradicted"
        }
        if any(value[0] not in valid_verdicts for value in verdicts.values()):
            print(
                "[RAG VERIFY] Unknown verdict in response",
                flush=True,
            )
            return None
        contradicted = any(
            verdict[0] == "contradicted"
            for verdict in verdicts.values()
        )
        contradicted_claims = [
            claim
            for number, claim in enumerate(claims, start=1)
            if verdicts.get(number, ("",))[0] == "contradicted"
        ]
        kept = [
            claim
            for number, claim in enumerate(claims, start=1)
            if verdicts.get(number) == ("supported", True)
        ]
        # Only individually supported AND question-relevant claims survive.
        # The overall answers_question flag is an additional safety check.
        answers_question = (
            bool(kept)
            and result.get("answers_question") is True
        )
        print(
            f"[RAG VERIFY] Supported claims: "
            f"{len(kept)}/{len(claims)} | "
            f"contradicted={contradicted} | "
            f"answers_question={answers_question}",
            flush=True,
        )
        # Claims the verifier judged unrelated to the question. A retry
        # must not reuse their evidence (see _retry_record).
        irrelevant = [
            claim
            for number, claim in enumerate(claims, start=1)
            if verdicts.get(number, ("", True))[1] is False
        ]
        sources_disagree = multi_record and result.get("sources_disagree") is True
        if sources_disagree:
            print("[RAG VERIFY] Sources give different rulings", flush=True)
        return {
            "kept": kept,
            "contradicted": contradicted,
            "contradicted_claims": contradicted_claims,
            "answers_question": answers_question,
            "irrelevant": irrelevant,
            "sources_disagree": sources_disagree,
        }
    async def _audit_answer_relevance(
        self, question, claims, passages, record_mode=False,
        original_question=None,
    ):
        """Independently audit relevance without trusting malformed model output.

        Retry one time on malformed output or an internal relevance/sufficiency
        disagreement. Never convert an invalid or negative audit into a pass.
        """
        if not claims or not passages:
            return False
        # Two or more different fatwa records: the auditor also says
        # whether they give conflicting rulings, so the answer can show
        # both views by source instead of blending them into one paragraph.
        multi_record = record_mode and len({
            str((claim.get("document") or {}).get("id") or "")
            for claim in claims
        }) > 1

        evidence_blocks = []
        for passage in passages:
            answer = str(passage["source_answer"])[:self.VERIFIER_PASSAGE_CHARS]
            source_question = str(passage["source_question"])[:350]
            evidence_blocks.append(
                f"PASSAGE {passage['source_index']}\n"
                f"Source question: {source_question or '(none)'}\n"
                f"Source answer: {answer}"
            )

        claim_blocks = []
        for i, claim in enumerate(claims, 1):
            claim_blocks.append(
                f"CLAIM {i} (PASSAGE {claim['source_index']})\n"
                f"Claim: {claim['text']}\n"
                f"Exact source quote: {claim['quote']}"
            )

        system = (
            "You are an independent question-relevance auditor. "
            "Use ONLY the question, claims, and cited source passages. "
            "The claims have already undergone a separate factual-support "
            "verification. Do not repeat general factual verification; "
            "check whether each claim actually answers the exact question. "
            "A true statement about a related subject is NOT relevant. "
            "First identify the requested answer type: count, name, "
            "definition, ruling, list, explanation, or other. "
            "For a how-many question, the claims must explicitly provide "
            "the requested count for the requested subject. Numbers about "
            "a related activity or its subparts do not count. "
            "For a who/which/when question, the claims must supply the "
            "requested identity or time. Reject a topical discussion "
            "that omits the requested fact. "
            "Reject changed attribution, reversed meaning, or a different "
            "person, event, action, or consequence. "
            "For a narrow factual question, one directly answering claim "
            "is sufficient, but merely related claims are not. "
            "Do not require the entire source to be summarized. "
            "A question asking for tafsir, interpretation, or explanation "
            "of a text is not answered merely by its virtues or rewards. "
            "For WHY/importance questions, a claim that merely instructs "
            "someone to do the good deed is NOT a reason why it is important. "
            "Require an explicitly supported reason, benefit, consequence, "
            "value or purpose, not just a definition or rule. For HOW questions, "
            "a story about somebody being angry is NOT a technique to manage "
            "anger unless it actually gives usable advice. Require concrete "
            "relevant actions, not descriptive anecdotes or general labels. "
            "For each claim ask: would removing it make the practical answer "
            "less useful? If no, mark irrelevant. "
            "For multi-part questions, ensure EACH requested part is addressed. "
            "For requests in detail, one short definition is insufficient. "
            "Ignore repeated paraphrases when judging overall sufficiency. "
            "A broad category is NOT the same as one particular subtype; "
            "do not accept a claim conflating the two. "
            "For a broad explanatory request, a single isolated detail may "
            "be insufficient unless the answer explicitly states its limits. "
            "Do not infer missing facts or use outside religious knowledge. "
            + (
                "Each passage answers another person's question. A claim "
                "that directly states the ruling for the exact act and the "
                "person or relationship in the user's question is relevant, "
                "even when another passage gives a ruling for a different "
                "person or situation. "
                if record_mode else ""
            )
            + "Return exactly one entry for EACH numbered claim, with IDs "
            "1 through the number of claims, no missing or extra entries. "
            + (
                "Also set sources_disagree=true only when two different "
                "passages give opposite or conflicting rulings on the exact "
                "question (e.g. one says improper, the other permitted); "
                "otherwise false. "
                if multi_record else ""
            )
            + "Return JSON only, in the shape: "
            + (
                '{"claims":[{"id":1,"relevant":true}],"answers_question":true,"sources_disagree":false}'
                if multi_record else
                '{"claims":[{"id":1,"relevant":true}],"answers_question":true}'
            )
        )
        # Urdu / Roman Urdu questions reach the audit as an English
        # rewrite. A wrong rewrite (e.g. Roman "gum" read as "recitation")
        # must not let an answer to a different question pass, so the
        # auditor also sees the user's own words, as the verifier does.
        question_line = question
        if (
            original_question
            and str(original_question).strip() != str(question).strip()
        ):
            question_line = (
                f"{question}\n"
                f"(Original wording: {str(original_question).strip()})\n"
                "The English line is a translation. If it and the original "
                "wording differ in meaning, judge against the original "
                "wording."
            )
        user = (
            f"EXACT USER QUESTION:\n{question_line}\n\n"
            f"AVAILABLE PASSAGES:\n{chr(10).join(evidence_blocks)}\n\n"
            f"PROPOSED CLAIMS ({len(claims)} total):\n"
            f"{chr(10).join(claim_blocks)}\n\n"
            "Decide relevance for each claim independently. "
            "Set answers_question=true only when the relevant claims, "
            "together, directly and sufficiently answer the exact question. "
            "A concise direct answer is sufficient for a narrow question."
        )

        expected_ids = set(range(1, len(claims) + 1))
        start = time.perf_counter()
        for attempt in (1, 2):
            retry_instruction = (
                "\n\nYour previous audit was invalid or internally inconsistent. "
                f"Return exactly {len(claims)} numbered claim entries, "
                "each with a boolean relevant value, and a boolean "
                "answers_question. Judge sufficiency from the exact question; "
                "do not reject a concise direct answer merely because the "
                "source passage contains other information."
                if attempt == 2 else ""
            )
            try:
                raw = await ollama_client.generate(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user + retry_instruction},
                    ],
                    json_mode=True,
                    task="verify",
                )
                if self.DEBUG_LOGGING:
                    print(
                        f"[RAG AUDIT] Attempt {attempt} raw output: "
                        f"{str(raw)[:2500]}", flush=True,
                    )
                result = self._parse_json(raw)
            except OllamaRequestError as error:
                # An Ollama failure on one prompt counts as a failed
                # attempt; the second attempt uses a different prompt.
                print(
                    f"[RAG AUDIT] Attempt {attempt} Ollama failed: {error}",
                    flush=True,
                )
                continue
            except (ValueError, TypeError, KeyError) as error:
                print(
                    f"[RAG AUDIT] Attempt {attempt} invalid JSON: {error}",
                    flush=True,
                )
                continue

            entries = result.get("claims")
            if not isinstance(entries, list) or len(entries) != len(claims):
                print(
                    f"[RAG AUDIT] Attempt {attempt}: expected "
                    f"{len(claims)} claims, received "
                    f"{len(entries) if isinstance(entries, list) else 'non-list'}",
                    flush=True,
                )
                continue

            verdicts = {}
            valid = True
            for entry in entries:
                if not isinstance(entry, dict):
                    valid = False
                    break
                identifier = entry.get("id")
                if isinstance(identifier, str) and identifier.strip().isdigit():
                    identifier = int(identifier.strip())
                if (
                    type(identifier) is not int
                    or identifier in verdicts
                    or type(entry.get("relevant")) is not bool
                ):
                    valid = False
                    break
                verdicts[identifier] = entry["relevant"]

            if not valid or set(verdicts) != expected_ids:
                print(
                    f"[RAG AUDIT] Attempt {attempt}: invalid claim IDs "
                    "or relevance values", flush=True,
                )
                continue

            overall = result.get("answers_question")
            if type(overall) is not bool:
                print(
                    f"[RAG AUDIT] Attempt {attempt}: invalid "
                    "answers_question value", flush=True,
                )
                continue

            print(
                f"[RAG AUDIT] Attempt {attempt}: claim relevance="
                f"{verdicts} | answers_question={overall}",
                flush=True,
            )
            if any(verdicts.values()) and not overall and attempt == 1:
                print(
                    "[RAG AUDIT] Relevant claim(s) but insufficient "
                    "overall answer; requesting one independent recheck",
                    flush=True,
                )
                continue

            relevant_claims = [
                claim for index, claim in enumerate(claims, start=1)
                if verdicts[index]
            ]
            print(
                "[TIMING] Independent relevance audit: "
                f"{time.perf_counter() - start:.2f}s",
                flush=True,
            )
            disagree = multi_record and result.get("sources_disagree") is True
            if disagree:
                print("[RAG AUDIT] Sources give different rulings", flush=True)
            return {
                "claims": relevant_claims,
                "answers_question": overall and bool(relevant_claims),
                "sources_disagree": disagree,
            }

        print(
            "[TIMING] Independent relevance audit: "
            f"{time.perf_counter() - start:.2f}s",
            flush=True,
        )
        print("[RAG AUDIT] Audit unresolved after two attempts", flush=True)
        return False
    @classmethod
    def _claim_semantic_key(cls, text):
        """Normalize cosmetic differences for conservative duplicate detection."""
        text = cls._clean_pdf_display_text(str(text)).casefold()
        # AA: British/American spelling of one narration
        # ("endeavours"/"endeavors", "honour"/"honor") is the same claim.
        text = re.sub(r"\b(\w{2,})our(s|ed|ing)?\b", r"\1or\2", text)
        text = re.sub(r"\b(?:allah.s apostle|the prophet|prophet muhammad)\s+(?:said|taught|instructed)\s*(?:that|:)?\s*", "", text)
        text = re.sub(r"\b(?:according to the prophet|as stated by the prophet)\b", "", text)
        text = cls._normalize_text(text)
        return " ".join(cls.DUPLICATE_SYNONYMS.get(w, w) for w in text.split())

    # Words that say the same thing, so two claims differing only in them
    # are one claim. Seen (mx-brother): "should wish for his brother what
    # he wishes for himself" and "should love for his brother what he
    # loves for himself" both shown. Only true synonyms: not the scope
    # check's wider groups (husband/wife -> woman).
    DUPLICATE_SYNONYMS = {
        "wish": "love", "wishes": "love", "wished": "love", "wishing": "love",
        "loves": "love", "loved": "love",
        "bath": "ghusl", "ablution": "wudu",
    }

    @classmethod
    def _semantic_duplicate(cls, left, right):
        """Conservatively remove near-copies, not distinct factual claims.

        Requires highly similar wording OR near-identical content tokens.
        Do not merge short list members, negated statements, modalities,
        quantities, or opposite claims merely because they share vocabulary.
        """
        a = cls._claim_semantic_key(left)
        b = cls._claim_semantic_key(right)
        if not a or not b:
            return False
        if a == b:
            return True
        aw, bw = a.split(), b.split()
        if min(len(aw), len(bw)) < 9:
            return False
        # Negation or differing explicit numeric facts must never be collapsed.
        negations = {"not", "never", "no", "without", "unless"}
        # "no God but Allah" and "none has the right ... but Allah" carry
        # the same negation.
        def negation_words(words):
            return {"no" if w == "none" else w for w in words} & negations
        if negation_words(aw) != negation_words(bw):
            return False
        quantities = set(re.findall(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", a))
        other_quantities = set(re.findall(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", b))
        if quantities != other_quantities:
            return False
        # A high text similarity is NOT enough if one substantive
        # qualifier is replaced by another (e.g. spot vs blister).
        edits = [
            (tag, aw[i:j], bw[k:l])
            for tag, i, j, k, l in SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes()
            if tag == "replace"
        ]
        # A changed sentence opener is often cosmetic; a change in the
        # middle/end may be a meaningful different example or condition.
        substantive_replacement = any(i > 0 for tag, old, new in edits
            for i in [next((n for n in range(len(aw)) if aw[n:n + len(old)] == old), 0)])
        if SequenceMatcher(None, a, b).ratio() >= 0.84 and not substantive_replacement:
            return True
        # Covers modest rewrites such as "will come a day when" while
        # avoiding generic topical overlap between long, distinct teachings.
        stop = {"a", "an", "the", "is", "are", "was", "were", "and", "or", "to",
                "of", "in", "on", "for", "by", "with", "that", "this", "it",
                "he", "she", "they", "there", "will", "be", "has", "have", "had"}
        a_terms = set(aw) - stop
        b_terms = set(bw) - stop
        if not a_terms or not b_terms:
            return False
        overlap = len(a_terms & b_terms) / max(len(a_terms | b_terms), 1)
        if overlap >= 0.87 and abs(len(aw) - len(bw)) <= 9:
            return True
        return cls._same_list(left, right, aw, bw)

    # Same idea in another translation's words. Seen ("What are the five
    # pillars of Islam?"): "testifying ... His Messenger, establishing
    # prayer, giving Zakat, performing Hajj" and "bearing testimony ... the
    # Apostle of Allah, establishment of Prayers, Giving alms, Pilgrimage"
    # were both shown.
    CONTENT_SYNONYMS = {
        "testimony": "testify", "apostle": "messenger", "alms": "zakat",
        "pilgrimage": "hajj", "prayer": "pray", "fasting": "fast",
    }
    CONTENT_STOP = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "and", "or",
        "to", "of", "in", "on", "upon", "for", "by", "with", "at", "from", "as",
        "that", "this", "these", "those", "it", "its", "he", "his", "him",
        "she", "her", "they", "their", "them", "there", "will", "shall",
        "has", "have", "had", "but", "who", "whoever", "which", "what",
        "one's", "also", "very", "do", "does", "did", "should", "must", "may",
    }

    @classmethod
    def _content_stem(cls, word):
        word = cls.CONTENT_SYNONYMS.get(word, word)
        for suffix in ("ments", "ment", "ings", "ing", "ies", "es", "ed", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[: -len(suffix)]
                break
        return cls.CONTENT_SYNONYMS.get(word, word)

    @classmethod
    def _same_list(cls, left, right, aw, bw):
        """Two claims that each list several items (three or more commas)
        whose items match one to one: every item of the shorter list shares
        a content word (after stems and synonyms) with an item of the other.
        The same list in two translations ("establishing prayer, giving
        Zakat, performing Hajj" / "offering prayers dutifully, paying Zakat,
        performing Hajj"). Only lists: in two ordinary sentences one
        differing word can be the whole teaching ("whoever fasts in
        Ramadan" / "whoever prays the nights of Ramadan"). Negation and
        numbers were already compared by the caller."""
        if str(left).count(",") < 3 or str(right).count(",") < 3:
            return False

        def items(text):
            parts = re.split(r",|;|\band\b", cls._claim_semantic_key_raw(text))
            result = []
            for part in parts:
                terms = {
                    cls._content_stem(w) for w in part.split()
                    if w not in cls.CONTENT_STOP and len(w) > 2
                }
                if terms:
                    result.append(terms)
            return result

        a_items, b_items = items(left), items(right)
        if min(len(a_items), len(b_items)) < 4 or abs(len(a_items) - len(b_items)) > 1:
            return False
        # A word shared by several items of a list ("washing the face,
        # washing the hands") cannot pair items up; only words that occur in
        # one item of each list can.
        def distinctive(item_list):
            counts = {}
            for item in item_list:
                for term in item:
                    counts[term] = counts.get(term, 0) + 1
            return [{t for t in item if counts[t] == 1} for item in item_list]
        shorter, longer = sorted((distinctive(a_items), distinctive(b_items)), key=len)
        matched = sum(1 for item in shorter if any(item & other for other in longer))
        return matched == len(shorter)

    @classmethod
    def _claim_semantic_key_raw(cls, text):
        """The semantic key with commas, semicolons and "and" kept, so a
        list can still be split into its items."""
        text = cls._clean_pdf_display_text(str(text)).casefold()
        text = re.sub(r"[^\w\s,;']", " ", text)
        return " ".join(text.split())

    @classmethod
    def _deduplicate_claims(cls, claims):
        """Keep the earliest source-verified claim for each near-identical idea.

        Preserve exact numbered list items, distinct names, and explicit
        different scopes; no new Islamic information is introduced here.
        """
        result = []
        for claim in claims:
            text = str(claim.get("text", "")).strip()
            if not text:
                continue
            # Numbered source list members are protected from semantic
            # merging. A claim that is itself the whole list (three or more
            # commas) is not a member: the five pillars hadith is numbered,
            # and its claim was kept next to the same list from a fatwa.
            def protected(item):
                return bool(
                    re.match(r"^\s*\d{1,2}[.)]\s+", str(item.get("quote", "")))
                    and str(item.get("text", "")).count(",") < 3
                )
            duplicate_index = None
            if not protected(claim):
                duplicate_index = next(
                    (
                        index for index, previous in enumerate(result)
                        if not protected(previous)
                        and cls._semantic_duplicate(text, previous.get("text", ""))
                    ),
                    None,
                )
            if duplicate_index is not None:
                # Prefer the hadith over a fatwa record quoting the same
                # hadith: fatwa sources carry no visible Bukhari citation.
                if (
                    cls._is_record_passage(result[duplicate_index])
                    and not cls._is_record_passage(claim)
                ):
                    print(
                        "[RAG QUALITY] Kept hadith claim over duplicate "
                        "fatwa claim",
                        flush=True,
                    )
                    result[duplicate_index] = claim
                continue
            result.append(claim)
        return result

    @staticmethod
    def _quality_coverage_report(question, claims):
        """Diagnostic only. Do not turn a supported partial answer into refusal."""
        q = str(question).casefold()
        text = " ".join(str(c.get("text", "")) for c in claims).casefold()
        concerns = []
        if re.search(r"\b(?:why|importance|important|significance|benefit)\b", q):
            if not re.search(r"\b(?:because|leads? to|helps?|benefits?|protects?|prevents?|supports?|\bso that\b|reason|purpose|allows?|enables?|results? in|reward|consequence|obligat|essential)\b", text):
                concerns.append("requested reason/importance not explicit")
        if re.search(r"\b(?:in detail|detailed|elaborate|explain .* in depth)\b", q):
            if len(text.split()) < 35:
                concerns.append("requested detail likely insufficient")
        if re.search(r"\bhow (?:can|do|should) (?:i|we)\b", q):
            if len(claims) < 2:
                concerns.append("practical guidance limited to one point")
        return concerns

    SCOPE_STOPWORDS = frozenset({
        "about", "according", "after", "also", "because", "before", "being",
        "can", "cannot", "could", "does", "doing", "done", "each", "even",
        "from", "give", "given", "have", "having", "into", "islam", "islamic",
        "just", "make", "many", "more", "most", "much", "must", "need",
        "only", "other", "over", "same", "should", "some", "such", "than",
        "that", "their", "them", "then", "there", "these", "they", "this",
        "those", "under", "upon", "very", "what", "when", "where", "which",
        "while", "will", "with", "would", "your", "yours", "allowed",
        "permissible", "evidence", "ruling", "prayer",
        # The question's own framing ("Does yellow MEAN my period is
        # over?"), not a detail of the user's situation.
        "mean", "means", "truly", "really",
    })

    # T: one spelling for terms the records write in several ways.
    TERM_VARIANTS = {
        "sunna": "sunna", "sunnah": "sunna", "sunnat": "sunna", "sunnas": "sunna",
        "sunnah's": "sunna", "sunan": "sunna",
        "fard": "fard", "fardh": "fard", "farz": "fard", "fardh's": "fard",
        "wajib": "wajib", "waajib": "wajib", "wajibs": "wajib",
        "haram": "haram", "haraam": "haram",
        "makruh": "makruh", "makrooh": "makruh", "makruhs": "makruh",
        "mustahab": "mustahab", "mustahabb": "mustahab",
        "tarawih": "tarawih", "taraweeh": "tarawih", "tarawee": "tarawih",
        "ghusl": "ghusl", "ghusal": "ghusl",
        "wudu": "wudu", "wudhu": "wudu", "wuzu": "wudu",
        "salah": "salat", "salat": "salat", "salaah": "salat", "namaz": "salat",
        "zakat": "zakat", "zakah": "zakat", "zakaat": "zakat",
        "quran": "quran", "qur'an": "quran",
    }

    @staticmethod
    def _word_stem(word):
        """Y: "breaking"/"break", "invalidated"/"invalidate" share a stem."""
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[:-len(suffix)]
                break
        if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "aeiouls":
            word = word[:-1]  # "stopp" -> "stop"
        if word.endswith("e") and len(word) > 4:
            word = word[:-1]
        return word

    # Scope check only: words that name the same thing, so "woman's
    # jewellery" in a claim matches "your wife's jewelry" in the record.
    # A record that speaks of "your husband" is answering a woman.
    SCOPE_SYNONYMS = {
        "husband": "woman", "husbands": "woman",
        "wife": "woman", "wives": "woman", "sister": "woman",
        "sisters": "woman", "woman": "woman", "women": "woman",
        "female": "woman", "females": "woman", "lady": "woman",
        "ladies": "woman",
        "jewellery": "jewel", "jewelry": "jewel", "jewelery": "jewel",
        "jewels": "jewel", "jewel": "jewel", "ornaments": "jewel",
        "gold": "jewel",
        "savings": "money", "saving": "money", "money": "money",
        "cash": "money", "wealth": "money", "funds": "money",
        # Records write "the obligatory bath" or "ablution" where the claim
        # says "ghusl" or "wudu" (braids record: "obligatory bath").
        "bath": "ghusl", "baths": "ghusl", "bathing": "ghusl",
        "ablution": "wudu", "ablutions": "wudu",
        # "wish for his brother what he wishes for himself" and "love for
        # his brother what he loves for himself" are the same teaching.
        "wish": "love", "wishes": "love", "wished": "love", "wishing": "love",
        "love": "love", "loves": "love", "loved": "love",
    }

    @classmethod
    def _scope_words(cls, text):
        words = set()
        for word in re.findall(r"[a-z]+", str(text or "").casefold()):
            if word in cls.SCOPE_SYNONYMS:
                words.add(cls.SCOPE_SYNONYMS[word])
                continue
            # "menses" in the claim and "menstruating" in the record are
            # the same word, not a detail the claim added.
            if word in cls.QUESTION_SYNONYMS:
                words.add(cls.QUESTION_SYNONYMS[word])
                continue
            word = cls.TERM_VARIANTS.get(word, word)
            if len(word) < 4 or word in cls.SCOPE_STOPWORDS:
                continue
            if word in cls.TERM_VARIANTS.values():
                words.add(word)
                continue
            word = word[:-1] if word.endswith("s") and len(word) > 4 else word
            word = cls.TERM_VARIANTS.get(word, word)
            if word in cls.TERM_VARIANTS.values():
                words.add(word)
                continue
            words.add(cls._word_stem(word))
        return words

    @classmethod
    def _record_claim_scope_problem(cls, claim, question):
        """Catch a claim that moves a fatwa onto the user's situation.

        Fatwa Q&A only. Two code checks, no LLM:
        1. The claim uses a word from the user's question (e.g. "parents")
           that appears nowhere in the cited record, while the record
           itself is about someone else (e.g. "distant relatives").
        2. The cited quote rules for a third person ("she may give") and
           the claim turns it into "you".
        """
        text = str(claim.get("text") or "")
        quote = str(claim.get("quote") or "")
        record_words = cls._scope_words(
            f"{claim.get('source_question') or ''} {claim.get('source_answer') or ''} {quote}"
        )
        moved = (cls._scope_words(text) & cls._scope_words(question)) - record_words
        if moved:
            return "claim adds " + ", ".join(sorted(moved)) + " (not in the cited record)"
        third_person = re.search(r"\b(?:she|he)\b", quote, re.I)
        if (
            third_person
            and re.search(r"\byou\b", text, re.I)
            and not re.search(r"\b(?:she|he|wife|husband)\b", text, re.I)
            and not re.search(r"\byou\b", quote, re.I)
        ):
            return f"quote is about '{third_person.group(0)}', claim says 'you'"
        # 3. The claim copies the original asker's own details (a number,
        # or "your journeys") from the record's question that the user
        # did not mention, e.g. "your journeys of 90 to 120 km".
        source_question = str(claim.get("source_question") or "")
        if source_question:
            user_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", str(question or "")))
            copied = [
                number for number in re.findall(r"\d+(?:[.,]\d+)?", text)
                if number not in user_numbers
                and re.search(rf"(?<![\d.,]){re.escape(number)}(?![\d])", source_question)
            ]
            if copied:
                return "claim copies the asker's details (" + ", ".join(copied) + ")"
            for match in re.finditer(r"\byour\s+([a-z][a-z'-]+)", text, re.I):
                # Compare on a short prefix so "prayers" matches "prayer".
                stem = re.escape(match.group(1).casefold()[:5])
                if (
                    re.search(rf"\b{stem}", source_question, re.I)
                    and not re.search(rf"\b{stem}", str(question or ""), re.I)
                ):
                    return f"claim copies the asker's details ('{match.group(0)}')"
        return None

    IN_LAW_PATTERN = re.compile(r"\b(?:in[- ]laws?|(?:mother|father|son|daughter|brother|sister)[- ]in[- ]laws?)\b", re.I)
    RELATIONSHIP_GROUPS = {
        "parents": re.compile(r"\b(?:parents?|mother|father|mom|mum|dad)\b", re.I),
        "spouse": re.compile(r"\b(?:wife|wives|husband|spouses?)\b", re.I),
        "children": re.compile(r"\b(?:child|children|sons?|daughters?|kids?)\b", re.I),
        "siblings": re.compile(r"\b(?:brothers?|sisters?|siblings?)\b", re.I),
        "grandparents": re.compile(r"\b(?:grandparents?|grandmother|grandfather)\b", re.I),
        "relatives": re.compile(r"\b(?:relatives?|kin|kinship)\b", re.I),
    }

    @classmethod
    def _relationship_groups(cls, text):
        text = str(text or "")
        groups = {"in-laws"} if cls.IN_LAW_PATTERN.search(text) else set()
        text = cls.IN_LAW_PATTERN.sub(" ", text)
        groups.update(
            name for name, pattern in cls.RELATIONSHIP_GROUPS.items()
            if pattern.search(text)
        )
        return groups

    # The person a question is about as the receiver ("give zakat TO my
    # parents", "spend ON my wife"), not the one doing the act ("my
    # mother's wudu", "can my wife pray ...").
    RELATIONSHIP_TARGET = re.compile(
        r"\b(?:to|for|towards?|with|on behalf of|on|upon|between|from)\b"
        r"(?=((?:\s+[\w'\u2019-]+){1,4}))",
        re.I,
    )

    @classmethod
    def _asked_relationship_groups(cls, question):
        """Relationships named after to/for/on/with...; a possessive word
        ("sister's", "mother's") names the owner, not the receiver, so it
        is left out."""
        words = []
        for match in cls.RELATIONSHIP_TARGET.finditer(str(question or "")):
            words.extend(
                word for word in match.group(1).split()
                if not re.search(r"['\u2019]s$", word, re.I)
            )
        return cls._relationship_groups(" ".join(words)) if words else set()

    RULING_WORDS = re.compile(r"\b(?:can|may|allowed|valid)\b", re.I)

    # Q: legal-status classes. A record claim that names one of these
    # must cite a quote naming the same class; "recommended" taken from
    # a sentence about travellers must not become the general ruling.
    STATUS_CLASSES = {
        "obligatory": re.compile(r"\b(?:wajib|waajib|fard\w*|farz|obligat\w*|mandatory|compulsory)\b", re.I),
        "sunna": re.compile(r"\b(?:sunna\w*|sunnat|sunan)\b", re.I),
        "recommended": re.compile(r"\b(?:recommended|mustahabb?|mandub|desirable)\b", re.I),
        "disliked": re.compile(r"\b(?:makruh|makrooh|disliked)\b", re.I),
        "forbidden": re.compile(r"\b(?:haram|haraam|forbidden|prohibited|impermissible|unlawful|not\s+(?:be\s+)?(?:permissible|permitted))\b", re.I),
    }

    @classmethod
    def _unquoted_status(cls, claim):
        text = str(claim.get("text") or "")
        quote = str(claim.get("quote") or "")
        for name, pattern in cls.STATUS_CLASSES.items():
            if pattern.search(text) and not pattern.search(quote):
                return name
        return None

    FRAGMENT_START = re.compile(r"^(?:[a-z]|(?:and|or|while|but|though|then|as well as)\b)", re.I)

    @classmethod
    def _merge_fragment_claims(cls, claims):
        """Z: the model sometimes cuts one source sentence into pieces
        ("... 'assisting in sin,'", "and seek Allah's refuge ...").
        When several claims cite the same record sentence and one of them
        is such a piece, show that verified source sentence once instead.
        """
        groups = {}
        for claim in claims:
            if not cls._is_record_passage(claim):
                continue
            key = cls._evidence_key(claim)
            groups.setdefault(key, []).append(claim)
        replace = {}
        for key, group in groups.items():
            quote = " ".join(str(group[0].get("quote") or "").split())
            if len(group) < 2 or not quote or len(quote) > 600:
                continue
            fragment = any(
                cls.FRAGMENT_START.match(str(c.get("text") or "").strip())
                and not str(c.get("text") or "").strip()[:1].isupper()
                or str(c.get("text") or "").strip().endswith((",", ",'", ",\"", ",’", ",”"))
                for c in group
            )
            if fragment:
                replace[key] = {**group[0], "text": quote}
        if not replace:
            return claims
        merged = []
        done = set()
        for claim in claims:
            key = cls._evidence_key(claim) if cls._is_record_passage(claim) else None
            if key in replace:
                if key not in done:
                    merged.append(replace[key])
                    done.add(key)
                continue
            merged.append(claim)
        print(
            f"[RAG QUALITY] Joined {len(claims) - len(merged)} sentence fragment claim(s) "
            "into the cited source sentence",
            flush=True,
        )
        return merged

    CONDITION_MARKER = re.compile(
        r"\b(?:minimum|maximum|at least|at most|only if|only when|only valid|"
        r"only whil(?:e|st)|unless|provided|as long as|more than|less than|"
        r"or more|or less|beyond|except|condition)\b",
        re.I,
    )
    QUERY_STOPWORDS = frozenset({
        "what", "when", "where", "which", "while", "does", "should", "would",
        "could", "have", "there", "their", "about", "with", "from", "that",
        "this", "into", "allowed", "permissible", "permitted", "islam",
    })
    MAX_ADDED_CONDITIONS = 2

    def _missing_condition_claims(
        self, question, raw_claims, passages, evidence_catalog,
        primary_record_id,
    ):
        """Fatwa records: add, word for word, up to 2 condition sentences
        (minimum, only if, unless, ...) from the main record that the model
        left out. They are checked by the verifier and audit like any other
        claim. No new information is written."""
        primary = next(
            (
                p for p in passages
                if str(p["document"].get("id") or "") == primary_record_id
            ),
            None,
        )
        if primary is None or not evidence_catalog:
            return []
        index = primary["source_index"]
        topics = {
            word[:5] for word in re.findall(r"[a-z]+", str(question).casefold())
            if len(word) >= 4 and word not in self.QUERY_STOPWORDS
        }
        if not topics:
            return []
        used_ids = {
            item.get("evidence_id") for item in raw_claims
            if isinstance(item, dict)
        }
        claim_keys = [
            self._normalize_text(str(item.get("text") or ""))
            for item in raw_claims if isinstance(item, dict)
        ]
        added = []
        for evidence_id, entry in evidence_catalog.items():
            if entry[0] != index or evidence_id in used_ids:
                continue
            span = " ".join(str(entry[1]).split())
            if not self.CONDITION_MARKER.search(span):
                continue
            # A quoted verse or hadith ("...touched by none except the
            # purified." [Quran, 56:79]) is evidence, not a condition.
            if re.match(r"^[\"\u201c\u2018'\u2026.]", span) or re.search(
                r"[\"\u201d\u2019]\s*(?:\[[^\]]*\]|\([^)]*\))?\s*\.?$", span
            ):
                continue
            # A quotation that starts here but ends in a later sentence
            # would be shown cut off ("it is mentioned: “Section: ...").
            if span.count("\u201c") > span.count("\u201d") or span.count('"') % 2:
                continue
            span_words = {
                word[:5] for word in re.findall(r"[a-z]+", span.casefold())
            }
            if not topics & span_words:
                continue
            key = self._normalize_text(span)
            if any(
                key in other or other in key
                or SequenceMatcher(None, key, other).ratio() >= 0.8
                for other in claim_keys if other
            ):
                continue
            added.append({
                "text": span,
                "source_index": index,
                "evidence_id": evidence_id,
            })
            print(
                f"[RAG CONDITION] Added condition from main record "
                f"({evidence_id}): {self._preview(span, 160)}",
                flush=True,
            )
            if len(added) >= self.MAX_ADDED_CONDITIONS:
                break
        return added

    MAIN_RULING_WORDS = re.compile(
        r"\b(?:should|must|shall|ought|is to be|are to be|best|better)\b", re.I
    )
    MAIN_RULING_LOOKBACK = 2

    def _missing_main_ruling_claim(
        self, raw_claims, passages, evidence_catalog, primary_record_id,
    ):
        """Fatwa records: when every quote-checked claim opens with a
        condition or follow-up ("If that is not possible, ...",
        "However, ..."), add, word for word, the plain ruling sentence
        that comes just before the first one used from the main record.
        It is checked by the verifier and audit like any other claim.
        No new information is written."""
        claims = [item for item in raw_claims if isinstance(item, dict)]
        if not claims or not evidence_catalog:
            return []
        if not all(
            self.CONDITIONAL_OPENING.search(str(item.get("text") or ""))
            for item in claims
        ):
            return []
        primary = next(
            (
                p for p in passages
                if str(p["document"].get("id") or "") == primary_record_id
            ),
            None,
        )
        if primary is None:
            return []
        index = primary["source_index"]
        spans = {}
        for evidence_id, entry in evidence_catalog.items():
            match = re.fullmatch(rf"P{index}E(\d+)", str(evidence_id))
            if match and entry[0] == index:
                spans[int(match.group(1))] = self._normalize_text(str(entry[1]))
        used = []
        for item in claims:
            if item.get("source_index") != index:
                continue
            quote = self._normalize_text(str(item.get("quote") or item.get("text") or ""))
            if not quote:
                continue
            for number, span in spans.items():
                if span and (quote in span or span in quote):
                    used.append(number)
                    break
        if not used:
            return []
        first = min(used)
        for number in range(first - 1, max(0, first - 1 - self.MAIN_RULING_LOOKBACK), -1):
            evidence_id = f"P{index}E{number}"
            entry = evidence_catalog.get(evidence_id)
            if not entry or entry[0] != index:
                continue
            span = " ".join(str(entry[1]).split())
            if self.CONDITIONAL_OPENING.search(span):
                continue
            # A quoted verse or hadith is evidence, not the ruling.
            if re.match(r"^[\"\u201c\u2018'\u2026.]", span) or re.search(
                r"[\"\u201d\u2019]\s*(?:\[[^\]]*\]|\([^)]*\))?\s*\.?$", span
            ):
                continue
            if span.count("\u201c") > span.count("\u201d") or span.count('"') % 2:
                continue
            if not (
                self._states_ruling(span)
                or self.DIRECT_RULING_WORDS.search(span)
                or self.MAIN_RULING_WORDS.search(span)
            ):
                continue
            print(
                f"[RAG CONDITION] Added main ruling before conditional claims "
                f"({evidence_id}): {self._preview(span, 160)}",
                flush=True,
            )
            return [{
                "text": span,
                "source_index": index,
                "evidence_id": evidence_id,
            }]
        return []
