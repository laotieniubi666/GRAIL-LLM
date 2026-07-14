from __future__ import annotations

import json
from typing import Dict

from .schemas import ContextRecord

SYSTEM_PROMPT = """You are a conservative linguistic annotation assistant.
Your task is to produce structured evidence, not the final grammaticalization
rank. Judge only the supplied occurrence. Use values between 0 and 1.
Return valid JSON and no surrounding prose.

Diagnostics:
- semantic_bleaching: loss of concrete lexical meaning.
- lexical_retention: retention of verbal/spatial/lexical meaning.
- decategorialization: loss of verb-like morphosyntactic freedom.
- syntactic_fixation: concentration in a stable dependency/construction slot.
- constructional_productivity: participation in productive grammatical constructions.
- learner_instability: likelihood of unstable/non-target use by learners.
- confidence: confidence grounded in the supplied evidence.
"""


def build_evidence_prompt(record: ContextRecord, corpus_features: Dict[str, float] | None = None) -> str:
    payload = {
        "environment": record.environment,
        "sentence": record.sentence,
        "target": record.target,
        "normalized_target": record.target_norm,
        "upos": record.upos,
        "dependency_relation": record.deprel,
        "head": {"form": record.head_form, "upos": record.head_upos},
        "dependents": record.dependents,
        "corpus_features": corpus_features or {},
    }
    schema = {
        "semantic_bleaching": 0.0,
        "lexical_retention": 0.0,
        "decategorialization": 0.0,
        "syntactic_fixation": 0.0,
        "constructional_productivity": 0.0,
        "learner_instability": 0.0,
        "confidence": 0.0,
        "rationale": "one or two evidence-grounded sentences",
        "evidence_span": "short span copied from the supplied sentence",
    }
    return (
        SYSTEM_PROMPT
        + "\nINPUT:\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n\nOUTPUT SCHEMA:\n"
        + json.dumps(schema, ensure_ascii=False, indent=2)
    )


def build_pair_prompt(left_summary: dict, right_summary: dict, environment: str) -> str:
    return f"""{SYSTEM_PROMPT}
Compare two prepositions using only the supplied summaries. A positive margin
means LEFT is more grammaticalized than RIGHT. Return JSON with keys margin
(in [-1,1]), confidence (in [0,1]), rationale, and evidence_spans.

ENVIRONMENT: {environment}
LEFT: {json.dumps(left_summary, ensure_ascii=False)}
RIGHT: {json.dumps(right_summary, ensure_ascii=False)}
"""
