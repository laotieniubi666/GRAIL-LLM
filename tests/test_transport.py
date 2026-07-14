from pathlib import Path

import yaml

from grail_llm.io import load_dataclasses
from grail_llm.schemas import EvidenceRecord, PairJudgment
from grail_llm.transport import GRAILTransport


def test_transport_is_antisymmetric_and_stable() -> None:
    root = Path(__file__).resolve().parents[1]
    evidence = load_dataclasses(root / "data/demo/evidence.jsonl", EvidenceRecord)
    labels = load_dataclasses(root / "data/demo/pair_labels.jsonl", PairJudgment)
    pairwise = load_dataclasses(root / "data/demo/pairwise_evidence.jsonl", PairJudgment)
    config = yaml.safe_load((root / "configs/default.yaml").read_text(encoding="utf-8"))["model"]
    model = GRAILTransport(
        temperature=config["temperature"],
        teleportation=config["teleportation"],
        spectral_limit=config["spectral_limit"],
        max_iter=80,
    )
    result = model.fit_transform(evidence, labels, pairwise)
    assert result.shared_margins.shape[0] == 20
    assert abs(result.shared_margins + result.shared_margins.T).max() < 1e-9
    assert abs(result.transition.sum(axis=1) - 1.0).max() < 1e-9
    assert result.spectral_norm <= config["spectral_limit"] + 1e-8
    assert abs(result.stationary.sum() - 1.0) < 1e-10
    assert len(result.ranking) == 20
