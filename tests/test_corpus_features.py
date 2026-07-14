from grail_llm.corpus_features import compute_candidate_features
from grail_llm.schemas import ContextRecord


def make_record(record_id: str, environment: str, upos: str, deprel: str, head_upos: str) -> ContextRecord:
    return ContextRecord(
        record_id=record_id,
        corpus="demo",
        environment=environment,
        split="test",
        sentence_id=record_id,
        sentence="示例",
        target="在",
        target_norm="在",
        token_id=1,
        lemma="在",
        upos=upos,
        deprel=deprel,
        head_id=2,
        head_form="例",
        head_upos=head_upos,
    )


def test_candidate_features_are_bounded() -> None:
    rows = [
        make_record("a", "learner", "VERB", "advcl", "VERB"),
        make_record("b", "native", "ADP", "case", "NOUN"),
        make_record("c", "native", "ADP", "case", "PROPN"),
    ]
    values = compute_candidate_features(rows)["在"]
    for key in ["functionalization", "syntactic_fixation", "head_selection_dispersion", "learner_instability"]:
        assert 0.0 <= values[key] <= 1.0
