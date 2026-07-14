from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

from .schemas import ContextRecord


# Candidate-level conversion only. We intentionally avoid changing sentence text.
TRAD_TO_SIMP = {
    "於": "于",
    "為": "为",
    "從": "从",
    "對": "对",
    "關於": "关于",
    "對於": "对于",
    "經過": "经过",
    "給": "给",
    "跟": "跟",
}


def normalize_candidate(text: str, aliases: Mapping[str, str] | None = None) -> str:
    value = text.strip()
    if aliases and value in aliases:
        return aliases[value]
    return TRAD_TO_SIMP.get(value, value)


def parse_conllu(path: str | Path) -> Iterator[Tuple[Dict[str, str], List[Dict[str, str]]]]:
    """Parse basic CoNLL-U without requiring a third-party package.

    Multiword-token lines (IDs such as 1-2) and empty nodes (IDs such as 3.1)
    are retained in neither the dependency graph nor the token count.
    """

    comments: Dict[str, str] = {}
    tokens: List[Dict[str, str]] = []

    def emit():
        nonlocal comments, tokens
        if tokens:
            result = (comments, tokens)
            comments = {}
            tokens = []
            return result
        comments = {}
        tokens = []
        return None

    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                item = emit()
                if item is not None:
                    yield item
                continue
            if line.startswith("#"):
                match = re.match(r"#\s*([^=]+?)\s*=\s*(.*)$", line)
                if match:
                    comments[match.group(1).strip()] = match.group(2).strip()
                continue
            cols = line.split("\t")
            if len(cols) != 10:
                raise ValueError(f"Expected 10 columns in {path}, got {len(cols)}: {line[:120]}")
            if "-" in cols[0] or "." in cols[0]:
                continue
            tokens.append(
                {
                    "id": cols[0],
                    "form": cols[1],
                    "lemma": cols[2],
                    "upos": cols[3],
                    "xpos": cols[4],
                    "feats": cols[5],
                    "head": cols[6],
                    "deprel": cols[7],
                    "deps": cols[8],
                    "misc": cols[9],
                }
            )
    item = emit()
    if item is not None:
        yield item


def infer_split(path: str | Path) -> str:
    name = Path(path).name.lower()
    for split in ("train", "dev", "test"):
        if f"-{split}." in name or f"_{split}." in name or f"-ud-{split}" in name:
            return split
    return "unspecified"


def extract_contexts(
    paths: Sequence[str | Path],
    corpus: str,
    environment: str,
    candidates: Iterable[str],
    aliases: Mapping[str, str] | None = None,
    provenance_quality: float = 1.0,
) -> List[ContextRecord]:
    candidate_set = {normalize_candidate(item, aliases) for item in candidates}
    records: List[ContextRecord] = []

    for input_path in paths:
        split = infer_split(input_path)
        for sentence_index, (comments, tokens) in enumerate(parse_conllu(input_path), start=1):
            by_id = {int(tok["id"]): tok for tok in tokens}
            children: Dict[int, List[Dict[str, str]]] = defaultdict(list)
            for tok in tokens:
                try:
                    children[int(tok["head"])].append(tok)
                except ValueError:
                    continue

            sentence = comments.get("text") or "".join(tok["form"] for tok in tokens)
            sentence_id = comments.get("sent_id", f"{Path(input_path).stem}-{sentence_index}")

            for tok in tokens:
                normalized_form = normalize_candidate(tok["form"], aliases)
                normalized_lemma = normalize_candidate(tok["lemma"], aliases)
                target_norm = normalized_form if normalized_form in candidate_set else normalized_lemma
                if target_norm not in candidate_set:
                    continue

                token_id = int(tok["id"])
                head_id = int(tok["head"]) if tok["head"].isdigit() else 0
                head = by_id.get(head_id, {})
                dep_rows = [
                    {
                        "id": int(child["id"]),
                        "form": child["form"],
                        "lemma": child["lemma"],
                        "upos": child["upos"],
                        "deprel": child["deprel"],
                    }
                    for child in sorted(children.get(token_id, []), key=lambda row: int(row["id"]))
                ]
                digest = hashlib.sha1(
                    f"{corpus}|{sentence_id}|{token_id}|{target_norm}".encode("utf-8")
                ).hexdigest()[:16]
                records.append(
                    ContextRecord(
                        record_id=digest,
                        corpus=corpus,
                        environment=environment,
                        split=split,
                        sentence_id=sentence_id,
                        sentence=sentence,
                        target=tok["form"],
                        target_norm=target_norm,
                        token_id=token_id,
                        lemma=tok["lemma"],
                        upos=tok["upos"],
                        deprel=tok["deprel"],
                        head_id=head_id,
                        head_form=head.get("form", "<ROOT>"),
                        head_upos=head.get("upos", "ROOT"),
                        dependents=dep_rows,
                        provenance_quality=float(provenance_quality),
                        metadata={"source_file": str(input_path), **comments},
                    )
                )
    return records
