from __future__ import annotations

import abc
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping

import numpy as np

from .prompts import build_evidence_prompt
from .schemas import ContextRecord, EvidenceRecord


REQUIRED_FIELDS = (
    "semantic_bleaching",
    "lexical_retention",
    "decategorialization",
    "syntactic_fixation",
    "constructional_productivity",
    "learner_instability",
    "confidence",
)


def _clip01(value: Any) -> float:
    try:
        return float(np.clip(float(value), 0.0, 1.0))
    except (TypeError, ValueError):
        return 0.0


def parse_json_object(text: str) -> Dict[str, Any]:
    """Extract the first JSON object from a model response."""
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("Model response did not contain a JSON object")
    value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Parsed JSON value is not an object")
    return value


class EvidenceBackend(abc.ABC):
    @abc.abstractmethod
    def annotate(self, record: ContextRecord, corpus_features: Mapping[str, float]) -> EvidenceRecord:
        raise NotImplementedError


@dataclass
class HeuristicBackend(EvidenceBackend):
    """Deterministic offline backend for smoke tests.

    It does not replace an LLM experiment. It turns observable UD properties
    into bounded pseudo-evidence so every stage of the public pipeline can run
    without model weights or network access.
    """

    confidence: float = 0.65

    def annotate(self, record: ContextRecord, corpus_features: Mapping[str, float]) -> EvidenceRecord:
        function_like = 1.0 if record.upos in {"ADP", "AUX", "SCONJ", "PART"} else 0.0
        dep_fixed = float(corpus_features.get("syntactic_fixation", 0.5))
        functionalization = float(corpus_features.get("functionalization", function_like))
        head_dispersion = float(corpus_features.get("head_selection_dispersion", 0.5))
        instability = float(corpus_features.get("learner_instability", 0.3))
        diachronic = float(corpus_features.get("diachronic_presence", 0.0))

        semantic_bleaching = np.clip(0.20 + 0.55 * functionalization + 0.10 * diachronic, 0, 1)
        lexical_retention = np.clip(0.80 - 0.55 * functionalization + 0.10 * (record.upos == "VERB"), 0, 1)
        decat = np.clip(0.15 + 0.65 * function_like + 0.10 * dep_fixed, 0, 1)
        fixation = np.clip(0.20 + 0.70 * dep_fixed, 0, 1)
        productivity = np.clip(0.20 + 0.45 * functionalization + 0.20 * head_dispersion, 0, 1)

        return EvidenceRecord(
            record_id=record.record_id,
            target_norm=record.target_norm,
            environment=record.environment,
            semantic_bleaching=float(semantic_bleaching),
            lexical_retention=float(lexical_retention),
            decategorialization=float(decat),
            syntactic_fixation=float(fixation),
            constructional_productivity=float(productivity),
            learner_instability=float(np.clip(instability, 0, 1)),
            confidence=float(np.clip(self.confidence * record.provenance_quality, 0, 1)),
            rationale="Deterministic UD-feature smoke-test evidence; not an LLM judgment.",
            evidence_span=record.target,
            corpus_features=dict(corpus_features),
            metadata={"backend": "heuristic"},
        )


class TransformersBackend(EvidenceBackend):
    """Optional local Hugging Face causal-LM backend with deterministic decoding."""

    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 384,
        device_map: str = "auto",
        trust_remote_code: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install the optional LLM dependencies: pip install -e '.[llm]'"
            ) from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map=device_map,
            torch_dtype="auto",
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.model_name_or_path = model_name_or_path

    def _generate(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = prompt
        inputs = self.tokenizer(rendered, return_tensors="pt")
        model_device = next(self.model.parameters()).device
        inputs = {key: value.to(model_device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def annotate(self, record: ContextRecord, corpus_features: Mapping[str, float]) -> EvidenceRecord:
        prompt = build_evidence_prompt(record, dict(corpus_features))
        raw = self._generate(prompt)
        payload = parse_json_object(raw)
        missing = [field for field in REQUIRED_FIELDS if field not in payload]
        if missing:
            raise ValueError(f"Model output missing required fields: {missing}")
        return EvidenceRecord(
            record_id=record.record_id,
            target_norm=record.target_norm,
            environment=record.environment,
            semantic_bleaching=_clip01(payload["semantic_bleaching"]),
            lexical_retention=_clip01(payload["lexical_retention"]),
            decategorialization=_clip01(payload["decategorialization"]),
            syntactic_fixation=_clip01(payload["syntactic_fixation"]),
            constructional_productivity=_clip01(payload["constructional_productivity"]),
            learner_instability=_clip01(payload["learner_instability"]),
            confidence=_clip01(payload["confidence"]),
            rationale=str(payload.get("rationale", "")),
            evidence_span=str(payload.get("evidence_span", "")),
            corpus_features=dict(corpus_features),
            metadata={"backend": "transformers", "model": self.model_name_or_path, "raw": raw},
        )


def annotate_many(
    records: Iterable[ContextRecord],
    candidate_features: Mapping[str, Mapping[str, float]],
    backend: EvidenceBackend,
) -> List[EvidenceRecord]:
    output: List[EvidenceRecord] = []
    for record in records:
        output.append(backend.annotate(record, candidate_features.get(record.target_norm, {})))
    return output
