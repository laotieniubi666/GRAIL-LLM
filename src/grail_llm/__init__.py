"""Public reference implementation of GRAIL-LLM.

This package reconstructs the algorithmic pipeline described in the paper from
its published equations. It is not the authors' original source code.
"""

from .schemas import ContextRecord, DiachronicAnchor, EvidenceRecord, PairJudgment
from .transport import GRAILTransport, TransportResult
from .ordinal import OrdinalDecoder
from .conformal import SplitConformalOrdinal

__all__ = [
    "ContextRecord",
    "EvidenceRecord",
    "DiachronicAnchor",
    "PairJudgment",
    "GRAILTransport",
    "TransportResult",
    "OrdinalDecoder",
    "SplitConformalOrdinal",
]

__version__ = "0.1.0"
