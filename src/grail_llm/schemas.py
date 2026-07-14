from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ContextRecord:
    """A target-preposition occurrence extracted from a dependency treebank."""

    record_id: str
    corpus: str
    environment: str
    split: str
    sentence_id: str
    sentence: str
    target: str
    target_norm: str
    token_id: int
    lemma: str
    upos: str
    deprel: str
    head_id: int
    head_form: str
    head_upos: str
    dependents: List[Dict[str, Any]] = field(default_factory=list)
    provenance_quality: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceRecord:
    """Six-dimensional role-labelled evidence for one context.

    `lexical_retention` is stored in its natural direction. The signed vector
    used by the model replaces it by `1 - lexical_retention`, matching Eq. (3).
    """

    record_id: str
    target_norm: str
    environment: str
    semantic_bleaching: float
    lexical_retention: float
    decategorialization: float
    syntactic_fixation: float
    constructional_productivity: float
    learner_instability: float
    confidence: float
    rationale: str = ""
    evidence_span: str = ""
    corpus_features: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def signed_vector(self) -> List[float]:
        return [
            self.semantic_bleaching,
            1.0 - self.lexical_retention,
            self.decategorialization,
            self.syntactic_fixation,
            self.constructional_productivity,
            self.learner_instability,
        ]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PairJudgment:
    """A labelled or LLM-derived pairwise grammaticalization judgment."""

    left: str
    right: str
    label: int
    environment: str = "shared"
    confidence: float = 1.0
    direct_margin: float = 0.0
    source: str = "expert_seed"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.label not in (-1, 0, 1):
            raise ValueError("label must be -1, 0, or +1")


@dataclass
class DiachronicAnchor:
    """Direction constraint between two evidence environments for one form.

    A positive direction means the later environment should receive a higher
    projected grammaticalization score than the earlier environment.
    """

    candidate: str
    earlier_environment: str
    later_environment: str
    direction: int = 1
    margin: float = 0.1
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.direction not in (-1, 1):
            raise ValueError("direction must be -1 or +1")
        if self.margin < 0:
            raise ValueError("margin must be non-negative")
