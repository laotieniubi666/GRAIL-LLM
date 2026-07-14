import numpy as np

from grail_llm.conformal import SplitConformalOrdinal
from grail_llm.ordinal import OrdinalDecoder


def test_ordinal_thresholds_and_conformal_sets() -> None:
    z = np.linspace(-2, 2, 25)
    y = np.repeat(np.arange(1, 6), 5)
    decoder = OrdinalDecoder(n_stages=5).fit(z, y)
    assert decoder.fit_ is not None
    assert np.all(np.diff(decoder.fit_.thresholds) > 0)
    probabilities = decoder.predict_proba(z)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    conformal = SplitConformalOrdinal(alpha=0.1).fit(probabilities[:10], y[:10])
    predictions = conformal.predict(probabilities[10:])
    assert len(predictions) == 15
    assert all(len(item.stages) >= 1 for item in predictions)
