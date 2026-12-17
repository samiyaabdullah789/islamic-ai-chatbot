from difflib import SequenceMatcher
import re
import unicodedata


class EvidenceMixin:
    """Quote spans: find and recover the exact source text a claim cites."""

    def _expand_short_quote(
        self,
        normalized_quote,
        source_text,
    ):
        # Short replies such as "Your mother." are exact but too
        # short to verify. Widen them to the enclosing source
        # sentence(s) so the quote stays verbatim from the source.
        if not normalized_quote:
            return None
        sentences = re.split(
            r'(?<=[.!?"])\s+',
            str(source_text),
        )
        for position, sentence in enumerate(sentences):
            if normalized_quote not in self._normalize_text(sentence):
                continue
            start = position
            text = sentence
            while (
                len(self._normalize_text(text).split()) < 5
                and start > 0
            ):
                start -= 1
                text = sentences[start] + " " + text
            if len(self._normalize_text(text).split()) >= 5:
                return text.strip()
            return None
        return None
    @classmethod
    def _recover_source_quote(cls, quote, source_text):
        """Recover a near-verbatim quote from the cited source, never invent text.
        Only formatting/minor copying errors qualify. Semantic similarity alone
        is deliberately insufficient. The independent claim verifier still
        checks whether the recovered evidence supports the claim.
        """
        quote_words = cls._normalize_text(quote).split()
        if not 5 <= len(quote_words) <= 120:
            return None
        source = str(source_text)
        # Keep offsets so the recovered quote is copied from the source itself.
        normalized_source = unicodedata.normalize("NFKC", source)
        matches = list(re.finditer(r"[^\W_]+", normalized_source.casefold()))
        words = [m.group() for m in matches]
        if len(words) < 5:
            return None
        length = len(quote_words)
        min_length = max(5, int(length * 0.80))
        max_length = min(len(words), int(length * 1.20) + 2)
        if min_length > max_length:
            return None
        # Require a strong literal overlap. Do not use semantic embeddings
        # to manufacture a quote from merely related source material.
        quote_set = set(quote_words)
        best = (0.0, None, None)
        for start in range(len(words) - min_length + 1):
            if words[start] not in quote_set:
                continue
            for window_length in range(min_length, min(max_length, len(words) - start) + 1):
                candidate_words = words[start:start + window_length]
                score = SequenceMatcher(
                    None, quote_words, candidate_words, autojunk=False
                ).ratio()
                if score > best[0]:
                    best = (score, start, start + window_length)
        score, start, end = best
        if start is None or score < 0.88:
            return None
        recovered = normalized_source[matches[start].start():matches[end - 1].end()]
        if len(cls._normalize_text(recovered).split()) < 5:
            return None
        return recovered
    @classmethod
    def _recover_list_item_quote(cls, quote, source_text):
        """Recover a copied numbered-list item when the model repeats a preamble.
        Only an exact contiguous suffix of the proposed quote is accepted.
        No missing words are fabricated. Semantic verification remains required.
        """
        quote_words = cls._normalize_text(quote).split()
        source = unicodedata.normalize("NFKC", str(source_text))
        tokens = list(re.finditer(r"[^\W_]+", source.casefold()))
        words = [m.group() for m in tokens]
        if len(quote_words) < 5 or len(words) < 5:
            return None
        # The model often repeats the common introduction before each item.
        # Recover the longest exact suffix from the original source instead.
        best = None
        for suffix_start in range(len(quote_words) - 5, -1, -1):
            suffix = quote_words[suffix_start:]
            length = len(suffix)
            for pos in range(len(words) - length + 1):
                if words[pos:pos + length] != suffix:
                    continue
                candidate = source[tokens[pos].start():tokens[pos + length - 1].end()]
                if best is None or length > best[0]:
                    best = (length, candidate)
            if best is not None:
                break
        # Require the recovered suffix to contain substantive evidence.
        if best is None or best[0] < 5:
            return None
        return best[1]
    @classmethod
    def _source_scope_conflict(cls, claim_text, source_answer):
        """Reject generic claims supported only by an explicitly qualified term.
        Example pattern: source says 'X-of-Y', claim asserts a rule for 'X'.
        This is a narrow guard, not a substitute for semantic verification.
        """
        claim = unicodedata.normalize("NFKC", str(claim_text)).casefold()
        source = unicodedata.normalize("NFKC", str(source_answer)).casefold()
        # Find hyphenated named subtypes, including X-ul-Y and X-al-Y.
        compounds = re.findall(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+){1,4}\b", source)
        for compound in compounds:
            root = compound.split("-")[0]
            if len(root) < 4:
                continue
            if re.search(r"\b" + re.escape(root) + r"\b", claim) and not re.search(
                r"(?<![a-z0-9-])" + re.escape(compound) + r"(?![a-z0-9-])", claim
            ):
                # A generic claim may still be valid if source independently
                # states the generic term outside the qualified compound.
                unqualified_source = re.sub(
                    r"(?<![a-z0-9-])" + re.escape(compound) + r"(?![a-z0-9-])",
                    " ", source
                )
                if not re.search(r"\b" + re.escape(root) + r"\b", unqualified_source):
                    return compound
        return None
    @staticmethod
    def _evidence_spans(source_answer):
        """Produce exact, source-owned evidence spans with stable local IDs."""
        source = str(source_answer).strip()
        # Prefer numbered items when present. Each item is a contiguous
        # substring, so the model cannot accidentally alter quoted wording.
        markers = list(re.finditer(r"(?<!\w)(?:\d{1,2}[.)])\s+(?=[A-Za-z])", source))
        spans = []
        if len(markers) >= 2:
            prefix = source[:markers[0].start()].strip()
            if prefix:
                spans.append(prefix)
            for i, marker in enumerate(markers):
                end = markers[i + 1].start() if i + 1 < len(markers) else len(source)
                chunk = source[marker.start():end].strip()
                if chunk:
                    spans.append(chunk)
        else:
            # Sentence boundaries only. Never split on abbreviations inside
            # a numbered list, and keep short passages intact.
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", source)
            if len(sentences) > 1:
                spans = [x.strip() for x in sentences if x.strip()]
            else:
                spans = [source] if source else []
        return spans[:40]
    RECORD_OPENING = re.compile(
        r"(?:answer\s*:?\s*)?(?:"
        r"(?:in the name of allah|bismillah)[^.\n]{0,80}?(?:merciful|compassionate|rah[ie]e?m)"
        r"(?:\s+and\s+(?:compassionate|merciful))?\s*[,.:;]?"
        r"|(?:wa\s*)?[‘’'`]?\s*(?:alaykum|alaikum|alaykuk)\s+(?:as|al)?[- ]?sala+m"
        r"(?:\s+wa\s+rahmatu?\s*-?(?:allah|llah)i?(?:\s+wa\s+barakatuh?u?)?)?\s*[,.!]?"
        r"|(?:as|al)?[- ]?sala+mu?\s*[‘’'`]?\s*(?:alaykum|alaikum)[^.!\n]{0,40}?[,.!]"
        r"|wa\s+rahmatu\s*-?\s*allah\s*[,.]"
        r")\s*",
        re.I,
    )
    RECORD_CLOSING = re.compile(
        r"(?:and allah (?:most high |subhanahu wa ta.ala )?knows best"
        r"|and allah is the guardian of success"
        r"|and allah alone gives success"
        r"|wa?s+[- ]?sala+m\b"
        r"|checked (?:and|&) approved)",
        re.I,
    )
    # "[2] say the basmala," is a list item too; it was dropped as a heading,
    # so answers skipped steps (tayammum lost "wipe your face").
    RECORD_LIST_ITEM = re.compile(r"^(?:\(?\d{1,2}[.)]|\[\d{1,2}\]|[a-z][.)])\s+\S")

    @classmethod
    def _record_evidence_spans(cls, source_answer):
        """V: evidence spans for a fatwa record.

        Inline enumerations such as "(1) `Abbas, (2) Harith" are part of
        one sentence, not a numbered list, and heading lines such as
        "The basis" are not evidence. Splitting on them shifted every
        evidence ID by one, so a correct claim got the wrong quote.
        Every span is still an exact substring of the record.
        """
        source = str(source_answer).strip()
        spans = []
        for line in re.split(r"\n+", source):
            line = line.strip()
            # Website greetings and sign-offs are not evidence ("Answer In
            # the Name of Allah, the Most Merciful ..." was copied into an
            # answer). Cut an opening formula off the line start; the rest
            # is still an exact substring of the record.
            for _ in range(3):
                opening = cls.RECORD_OPENING.match(line)
                if not opening:
                    break
                line = line[opening.end():].strip()
            if not line or cls.RECORD_CLOSING.match(line):
                continue
            words = line.split()
            if (
                len(words) <= 6
                and line[-1] not in ".!?:;\"')]”’"
                and not cls.RECORD_LIST_ITEM.match(line)
            ):
                continue  # heading such as "The basis", "The proper way"
            if cls.RECORD_LIST_ITEM.match(line):
                spans.append(line)
                continue
            spans.extend(
                part.strip()
                for part in re.split(r"(?<=[.!?])\s+(?=[A-Z\[“\"])", line)
                if part.strip()
            )
        return spans[:40] or ([source] if source else [])

    def _build_evidence_catalog(self, passages):
        catalog = {}
        blocks = []
        for passage in passages:
            idx = passage["source_index"]
            spans = (
                self._record_evidence_spans(passage["source_answer"])
                if self._is_record_passage(passage)
                else self._evidence_spans(passage["source_answer"])
            )
            for number, span in enumerate(spans, 1):
                evidence_id = f"P{idx}E{number}"
                catalog[evidence_id] = (idx, span)
                blocks.append(f"{evidence_id}: {span}")
        return catalog, "\n".join(blocks)

    # Words that say who spoke rather than what was said: a fatwa writes
    # "the Prophet explained", the hadith "Allah's Apostle said".
    NARRATION_WORDS = frozenset({
        "prophet", "apostle", "messenger", "allah", "said", "says", "saying",
        "explained", "stated", "told", "according", "that", "this", "with",
        "from", "which", "will", "have", "they", "their", "there", "while",
        "when", "what", "were", "been", "upon", "peace", "bless", "blessings",
    })

    @classmethod
    def _cite_quoted_hadith(cls, claims, passages):
        """A fatwa claim taken from a hadith the fatwa quotes cites that
        hadith instead, when the hadith is itself among the passages.

        Fatwas often quote the hadith a question is about ("The strong is
        not the one who overcomes the people by his strength..."), and the
        model then cites the fatwa. The primary source is the better
        citation. The verifier still checks the claim against the hadith.
        A claim counts as taken from the hadith when its quote lies inside
        the hadith, or when the hadith lies inside its quote (a fatwa
        paragraph quoting it) and the claim's own words are the hadith's.
        """
        hadiths = [p for p in passages if not cls._is_record_passage(p)]
        if not hadiths:
            return claims

        def words(text):
            return {
                w for w in re.findall(r"[a-z]+", str(text or "").casefold())
                if len(w) >= 4 and w not in cls.NARRATION_WORDS
            }

        def inside(part, whole):
            return len(part & whole) / len(part) if part else 0.0

        result = []
        for number, claim in enumerate(claims, 1):
            if cls._is_record_passage(claim):
                quote_words = words(claim.get("quote"))
                text_words = words(claim.get("text"))
                for hadith in hadiths:
                    hadith_words = words(hadith["source_answer"])
                    if len(hadith_words) < 4:
                        continue
                    quoted = (
                        len(quote_words) >= 6 and inside(quote_words, hadith_words) >= 0.85
                    ) or (
                        inside(hadith_words, quote_words) >= 0.8
                        and len(text_words) >= 4
                        and inside(text_words, hadith_words) >= 0.8
                    )
                    if quoted:
                        print(
                            f"[RAG EVIDENCE] Claim {number}: taken from the hadith in "
                            f"passage {hadith['source_index']}; citing the hadith",
                            flush=True,
                        )
                        claim = {
                            **claim,
                            "source_index": hadith["source_index"],
                            "document": hadith["document"],
                            "source_question": hadith["source_question"],
                            "source_answer": hadith["source_answer"],
                            "quote": hadith["source_answer"],
                        }
                        break
            result.append(claim)
        return result

    @classmethod
    def _match_record_evidence(cls, text, index, evidence_catalog, passage_map):
        """Fatwa records only: find the evidence span a claim was written from.

        Used when the model returns an evidence ID that is not in the
        catalog. The claim still goes through quote and verifier checks.
        Returns (passage index, span, evidence ID) or None.
        """
        words = set(re.findall(r"[a-z]+", str(text or "").casefold()))
        if len(words) < 4:
            return None
        best = None
        for evidence_id, (idx, span) in evidence_catalog.items():
            passage = passage_map.get(idx)
            if passage is None or not cls._is_record_passage(passage):
                continue
            span_words = set(re.findall(r"[a-z]+", span.casefold()))
            if not span_words:
                continue
            score = len(words & span_words) / len(words)
            if idx == index:
                score += 0.05
            if best is None or score > best[0]:
                best = (score, idx, span, evidence_id)
        if best is None or best[0] < 0.7:
            return None
        return best[1], best[2], best[3]
