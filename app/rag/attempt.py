"""State of one answer attempt, passed between the pipeline steps."""

from dataclasses import dataclass, field


class Finished(Exception):
    """Raised by a step that has decided the reply (a refusal, or the
    result of the one retry). RAGPipeline._generate returns `reply`."""

    def __init__(self, reply: str):
        super().__init__(reply)
        self.reply = reply


@dataclass
class Attempt:
    # The request
    question: str
    conversation_history: list
    madhhab: str | None
    retry_mode: bool
    previous_attempt: dict | None
    response_language: str
    retrieval_query: str
    general_question: bool
    pipeline_start: float

    # Search and selection
    documents: list | None = None
    definition_topic: str | None = None
    passages: list | None = None
    all_passages_for_audit: list | None = None
    primary_record_id: str | None = None
    exact_record_ids: list = field(default_factory=list)

    # Generation
    evidence_catalog: dict | None = None
    record_mode: bool = False
    raw_claims: list | None = None
    generated_count: int = 0

    # Checks
    added_condition_keys: set = field(default_factory=set)
    verified_claims: list | None = None
    hadith_request: bool = False
    kept_claims: list | None = None
    sources_disagree: bool = False

    # Answer
    answer: str | None = None
    madhhab_note: bool = False
    differing_parts: list | None = None
