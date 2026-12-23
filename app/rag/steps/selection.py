import re
import time
from app.llm.client import ollama_client


class SelectionMixin:
    """Pick which reranked passages go to answer generation."""

    @staticmethod
    def _question_needs_multiple_sources(question):
        """Detect explicit requests for a collection or comparison.
        Ordinary single-answer questions use one primary source to avoid
        combining an on-topic answer with a merely related anecdote.
        """
        q = " ".join(str(question).casefold().split())
        return bool(re.search(
            r"\b(?:list|enumerate|compare|differences|similarities|"
            r"several|multiple|various|examples|all the|both|"
            r"how many|what are the|which are the|"
            r"importance of|significance of|teach about|"
            r"teachings about|benefits of|virtues of|"
            r"why is|why are|explain|describe|"
            r"how can|how should|how do i|ways to)\b",
            q,
        ))
    @classmethod
    def _frequency_evidence_score(cls, question, passage):
        """Rank direct frequency evidence, not internal unit measurements.

        This is a generic evidence-quality signal. It does not supply any
        answer number or Islamic fact; retrieved documents supply all facts.
        """
        q = " ".join(str(question).casefold().split())
        if not re.search(r"\bhow many times\b.*\bpray\b.*\b(?:day|daily|night|week)\b", q):
            return 0
        text = str(passage.get("source_answer", passage.get("content", "")))
        text = " ".join(cls._clean_pdf_display_text(text).casefold().split())
        # Exact frequency or count of prayers. A reference merely to rakats,
        # to one individual prayer, or to optional night prayer earns no score.
        number = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
        direct = (
            rf"\b{number}\s+(?:(?:daily|obligatory|compulsory|required|regular|congregational)\s+){{0,4}}prayers?\b",
            rf"\b{number}\s+times?\s+(?:a|per|each|every)\s+(?:day|night|week)\b",
            rf"\bprayers?\b.{{0,50}}\b{number}\s+times?\b",
        )
        return 3 if any(re.search(pat, text) for pat in direct) else 0

    def _prioritize_direct_evidence(self, question, documents):
        """Stable promotion of directly responsive evidence after reranking.

        Does not bypass the model, quote matching, verification or citations.
        """
        if not documents:
            return documents
        scored = [(self._frequency_evidence_score(question, {"source_answer": self._split_sections(d.get("content", ""))[1]}), i, d)
                  for i, d in enumerate(documents)]
        if not any(score for score, _, _ in scored):
            return documents
        ordered = [d for _, _, d in sorted(scored, key=lambda x: (-x[0], x[1]))]
        print("[RAG PRIORITY] Promoted direct count/frequency evidence", flush=True)
        return ordered

    # Acts a question can name, with the words a passage about that act
    # uses. Seen (speech-en, "What should a believer do if he cannot say
    # something good?"): the selector chose a hadith with the same "if I
    # cannot do that?" pattern about a different deed (refrain from
    # harming others) over "should talk what is good or keep quiet". A
    # prompt rule did not change its choice. Passage words leave out "say"
    # and "said": every narration has "the Prophet said".
    ASKED_ACTS = {
        "speech": (
            # Only speech as a moral act ("say something good", "keep
            # silent", "the tongue"), not "what should one say when
            # sneezing?", whose answer is a phrase to say.
            re.compile(
                r"\b(?:say|saying|speak|speaking|talk|talking)\s+"
                r"(?:something\s+|anything\s+|what\s+is\s+)?(?:good|evil|ill|bad|well|nothing)\b"
                r"|\b(?:keep|keeping|remain|remaining|stay|staying)\s+(?:silent|quiet)\b"
                r"|\bsilence\b|\btongue\b",
                re.I,
            ),
            re.compile(r"\b(?:talk|talks|talking|speak|speaks|speaking|tongue|silent|silence|quiet)\b", re.I),
        ),
    }

    def _match_asked_act(self, question, passages, primary):
        """Replace a primary passage that never mentions the act the
        question names with the best-ranked passage that does."""
        by_index = {p["source_index"]: p for p in passages}
        for act, (in_question, in_passage) in self.ASKED_ACTS.items():
            if not in_question.search(str(question or "")):
                continue
            def mentions(passage):
                return bool(in_passage.search(str(passage.get("source_answer") or "")))
            if mentions(by_index[primary]):
                return primary
            other = next((p["source_index"] for p in passages if mentions(p)), None)
            if other is None:
                return primary
            print(
                f"[RAG SELECT] Primary {primary} does not mention the {act} asked "
                f"about; using passage {other}",
                flush=True,
            )
            return other
        return primary

    # A run of at least four Arabic-script words, with the digits,
    # brackets and punctuation between them.
    ARABIC_WORD = r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+"
    ARABIC_RUN = re.compile(
        ARABIC_WORD
        + r"(?:[\s\d()\[\].,:;!?\-\u00AB\u00BB\"'/\u060C\u061B\u061F\u06D4\u0660-\u0669]+"
        + ARABIC_WORD + r"){3,}"
    )
    LATIN_LETTER = re.compile(r"[A-Za-z]")

    @classmethod
    def _selection_text(cls, text):
        """Passage text for the selector only: quotations of four or more
        Arabic words (book references of fatwas, up to half of an askimam
        answer) replaced by a marker. The selector judges which passage
        answers the question from the English ruling, and Arabic costs
        about twice the tokens of English. A passage with little English
        (an Urdu text) is kept whole. Answer generation and verification
        still get the full text."""
        text = str(text or "")
        if len(cls.LATIN_LETTER.findall(text)) < 100:
            return text
        return cls.ARABIC_RUN.sub("[Arabic text omitted]", text)

    async def _select_relevant_passages(self, question, passages):
        """Compare evidence in different orders, adjudicating disagreements.
        This is a conservative experiment, not a guarantee of relevance.
        Source indexes always refer to the original prepared passages.
        """
        if not passages:
            return []
        if len(passages) == 1:
            return passages
        multi = self._question_needs_multiple_sources(question)
        valid_indexes = {p["source_index"] for p in passages}
        async def compare(candidates, attempt):
            blocks = []
            for passage in candidates:
                blocks.append(
                    f"PASSAGE {passage['source_index']}\n"
                    f"Source question: {passage['source_question'] or '(none)'}\n"
                    f"Source answer: {self._selection_text(passage['source_answer'])[:self.VERIFIER_PASSAGE_CHARS]}"
                )
            system = (
                "You select evidence for an Islamic question-answering system. "
                "Use only the supplied passages, not outside knowledge. "
                "Identify the exact action, subject, and outcome asked about. "
                "Choose evidence only if it supports an answer to the exact question. "
                "Do not equate tafsir or interpretation with virtues, rewards, "
                "or a mere mention of the text. "
                "For broad explanatory questions, select passages containing "
                "distinct practical actions, clear reasons, benefits, consequences, "
                "or examples that directly help answer the user's request. "
                "If asked HOW to improve, prefer actionable guidance over a "
                "list of general foundational beliefs. If asked WHY, prefer a "
                "passage explaining a reason or value over a passage that only "
                "mentions the topic. Do not treat two narrations of the same "
                "advice as two different supporting points. A partial passage "
                "supports only a qualified partial answer, never a complete "
                "general explanation. "
                "Shared words or a generally related moral lesson are insufficient. "
                "For reward questions, prefer evidence connecting the requested "
                "behavior to its actual consequence, not a different event. "
                "For reward questions, the source must connect the SAME action "
                "to the reward. For speech questions, distinguish speaking good "
                "from unrelated good deeds. "
                "A reward for avoiding evil is not necessarily evidence for a "
                "question about speaking good or remaining silent. "
                "A reward for a particular historical event is not necessarily "
                "the general reward asked about. Do not prefer list position. "
                "For a count/frequency question, a statement about the number "
                "of constituent units (such as repetitions in one act) is not "
                "the number of requested acts. Give direct count evidence priority. "
                "For a general ruling question, prefer a passage that states "
                "the general ruling over one about a narrower special case "
                "(a particular body part, illness or situation) the user did "
                "not mention. "
                "If no passage directly answers, choose null. "
                "Return JSON only: primary_index (integer or null), "
                "supporting_indexes (list of integers). For a narrowly scoped factual question, prefer one "
                "direct passage. For a broad explanatory question, return "
                "additional supporting passages only if they contribute "
                "distinct, directly relevant points. Never include "
                "passages merely because they mention the topic."
            )
            candidate_text = "\n\n".join(blocks)
            user = (
                f"EXACT QUESTION:\n{question}\n\n"
                f"MULTIPLE DISTINCT ANSWERS REQUESTED: {'yes' if multi else 'no'}\n\n"
                f"CANDIDATES:\n{candidate_text}\n\n"
                "Return original PASSAGE numbers, not positions."
            )
            raw = await ollama_client.generate(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                json_mode=True,
                task="verify",
            )
            result = self._parse_json(raw)
            primary = result.get("primary_index")
            supporting = result.get("supporting_indexes")
            if primary is not None and (
                type(primary) is not int or primary not in valid_indexes
            ):
                raise ValueError("Invalid primary evidence index")
            if not isinstance(supporting, list) or any(
                type(i) is not int or i not in valid_indexes
                for i in supporting
            ) or len(supporting) != len(set(supporting)):
                raise ValueError("Invalid supporting evidence indexes")
            supporting = [i for i in supporting if i != primary]
            print(
                f"[RAG SELECT] Attempt {attempt}: primary={primary} | "
                f"supporting={supporting}",
                flush=True,
            )
            return primary, supporting
        start = time.perf_counter()
        try:
            primary, supporting = await compare(passages, 1)
        except (ValueError, TypeError, KeyError) as error:
            print(f"[RAG SELECT] Selection failed: {error}; "
                  "passing reranked evidence to strict verification", flush=True)
            return passages[:self.MAX_PASSAGES]
        finally:
            print(
                f"[TIMING] Evidence selection: {time.perf_counter() - start:.2f}s",
                flush=True,
            )
        if primary is None:
            print("[RAG SELECT] No direct primary; retaining candidates for verification", flush=True)
            return passages[:self.MAX_PASSAGES]
        primary = self._match_asked_act(question, passages, primary)
        # Preserve the selector's direct evidence instead of silently filling
        # every empty slot with merely top-ranked (and possibly off-topic)
        # material.  One reranked alternative is retained as a safety net:
        # the selector may have missed a directly responsive document.
        # Explicit counts/lists can still use all five distinct sources.
        chosen = [primary]
        if multi:
            chosen.extend(supporting[:self.MAX_PASSAGES - 1])
        chosen = list(dict.fromkeys(chosen))[:self.MAX_PASSAGES]
        by_index = {p["source_index"]: p for p in passages}
        if (
            self._is_legal_status_question(question)
            and not self._is_record_passage(by_index[primary])
        ):
            # U: a hadith narration rarely states a legal status; a fatwa
            # record does. Put the selector's supporting record (or the
            # best-ranked record) first and keep the hadith after it.
            record = next(
                (i for i in supporting if self._is_record_passage(by_index[i])),
                None,
            )
            if record is None:
                record = next(
                    (p["source_index"] for p in passages if self._is_record_passage(p)),
                    None,
                )
            if record is not None:
                chosen = [record] + [i for i in chosen if i != record]
                chosen = chosen[:self.MAX_PASSAGES]
                print(
                    f"[RAG SELECT] Legal-status question: record {record} placed before hadith {primary}",
                    flush=True,
                )
        if (
            len(chosen) == 1
            and supporting
            and self._is_ruling_question(question)
        ):
            # A ruling question ("wajib or sunnah?", "does bleeding break
            # wudu?") is often answered by two records giving different
            # scholars' positions. Keep the selector's own supporting record
            # rather than replacing it with the next reranked passage;
            # prefer one from a different school than the main record.
            records = [i for i in supporting if self._is_record_passage(by_index[i])]
            main_school = self._record_school(by_index[primary])
            asked = self._question_keys(question)
            def overlap(i):
                return len(asked & self._question_keys(by_index[i].get("source_question")))
            others = [
                i for i in records
                if main_school
                and self._record_school(by_index[i])
                and self._record_school(by_index[i]) != main_school
                # Only a record asking about the same thing, not e.g. a
                # Shafi'i answer about entering the kitchen.
                and overlap(i) >= 2
            ]
            # The other school's record whose question is closest to the
            # user's; ties keep the selector's order.
            record = (
                max(others, key=lambda i: (overlap(i), -others.index(i)))
                if others else (records[0] if records else None)
            )
            if record is not None:
                chosen.append(record)
                print(
                    f"[RAG SELECT] Legal-status question: kept supporting record {record}",
                    flush=True,
                )
        if len(chosen) == 1:
            # The selector's own supporting passage comes before the next
            # reranked one: the reranker's top passage can be off-topic
            # (e.g. nafl after witr instead of a second witr-behind-a-
            # Shafi'i fatwa), while the selector read the question.
            alternative = None
            if (
                self._is_record_passage(by_index[chosen[0]])
                and not self._is_legal_status_question(question)
            ):
                # A fatwa was chosen for a question that is not about a
                # legal status ("What advice did the Prophet give about
                # anger?"): keep a hadith the selector supports, so the
                # answer can cite the hadith rather than only the fatwa
                # quoting it.
                alternative = next(
                    (i for i in supporting
                     if i not in chosen and not self._is_record_passage(by_index[i])),
                    None,
                )
            if alternative is None:
                alternative = next(
                    (i for i in supporting if i not in chosen),
                    None,
                )
            if alternative is None:
                alternative = next(
                    (p["source_index"] for p in passages
                     if p["source_index"] not in chosen),
                    None,
                )
            if alternative is not None:
                chosen.append(alternative)
        passage_map = {p["source_index"]: p for p in passages}
        # S: mark the record the selector itself chose as the main
        # evidence (or the supporting record U moved in front of a hadith).
        # Passage dicts are built fresh for every request.
        if self._is_record_passage(passage_map[chosen[0]]) and (
            chosen[0] == primary or chosen[0] in supporting
        ):
            passage_map[chosen[0]]["selector_primary"] = True
        print(f"[RAG SELECT] Candidate evidence indexes: {chosen}", flush=True)
        return [passage_map[index] for index in chosen]
