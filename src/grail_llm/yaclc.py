from __future__ import annotations

import difflib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Sequence


def iter_yaclc(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc


def _candidate_spans(sentence: str, candidate: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    while True:
        index = sentence.find(candidate, start)
        if index < 0:
            break
        spans.append((index, index + len(candidate)))
        start = index + max(len(candidate), 1)
    return spans


def _span_touched(source: str, correction: str, span: tuple[int, int]) -> bool:
    matcher = difflib.SequenceMatcher(a=source, b=correction, autojunk=False)
    left, right = span
    for tag, i1, i2, _, _ in matcher.get_opcodes():
        if tag == "equal":
            continue
        # Insertions at either boundary are treated as context changes rather
        # than direct target edits; replacements/deletions overlapping the span
        # count as target instability.
        if i1 < right and i2 > left:
            return True
    return False


def estimate_candidate_error_rates(
    rows: Iterable[Mapping],
    candidates: Sequence[str],
) -> Dict[str, float]:
    """Estimate a transparent candidate-level correction-touch rate.

    This is a proxy, not the paper's unpublished learner-error annotation. For
    each original occurrence, it measures the annotator-weighted fraction of
    grammatical corrections whose edit span overlaps the candidate.
    """

    touched = defaultdict(float)
    total = defaultdict(float)
    for row in rows:
        sentence = str(row.get("sentence_text", ""))
        annotations = [item for item in row.get("sentence_annos", []) if int(item.get("is_grammatical", 0)) == 1]
        for candidate in candidates:
            spans = _candidate_spans(sentence, candidate)
            if not spans:
                continue
            for annotation in annotations:
                correction = str(annotation.get("correction", ""))
                weight = float(annotation.get("annotator_count", 1.0))
                for span in spans:
                    total[candidate] += weight
                    touched[candidate] += weight * float(_span_touched(sentence, correction, span))
    return {
        candidate: (touched[candidate] / total[candidate] if total[candidate] > 0 else 0.0)
        for candidate in candidates
    }
