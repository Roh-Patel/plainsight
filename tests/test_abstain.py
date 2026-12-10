"""T26 (D072): threshold rule, rates, Wilson CI, AUROC and the off-topic validator. No GPU or I/O."""
import json
import math

import numpy as np
import pytest

from app.calibrate_abstain import auroc, quantiles, rate, threshold_from, top_of, wilson
from app.validate_offtopic import PER_TIER, check, parse_draft, to_jsonl


def test_threshold_is_5th_percentile_linear():
    scores = list(range(101))                       # 0..100: 5th percentile is exactly 5
    assert threshold_from(scores) == 5.0
    s = [3.0, -1.0, 2.0, 0.5]
    assert threshold_from(s) == pytest.approx(np.percentile(s, 5))
    assert threshold_from([1.0, 2.0]) == pytest.approx(1.05)   # linear interpolation
    with pytest.raises(ValueError):
        threshold_from([])
    with pytest.raises(ValueError):
        threshold_from([1.0, None])


def test_threshold_caps_val_false_abstention():
    rng = np.random.default_rng(0)
    s = rng.normal(size=6524).tolist()
    r = rate(s, threshold_from(s))
    assert r["abstained"] == 327                  # interpolated: 5.01%, i.e. about 5%
    assert r["rate"] == pytest.approx(0.05, abs=0.001)


def test_rate_counts_none_as_abstained():
    r = rate([None, 0.0, 1.0, 2.0], 1.0)
    assert (r["n"], r["abstained"], r["rate"]) == (4, 2, 0.5)
    assert r["ci95"][0] < 0.5 < r["ci95"][1]


def test_wilson():
    lo, hi = wilson(0, 30)
    assert lo == 0.0 and hi == pytest.approx(0.1135, abs=1e-4)
    lo, hi = wilson(15, 30)
    assert lo == pytest.approx(0.3315, abs=1e-4) and hi == pytest.approx(0.6685, abs=1e-4)
    assert wilson(30, 30)[1] == pytest.approx(1.0)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_auroc():
    assert auroc([3, 4], [1, 2]) == 1.0
    assert auroc([1, 2], [3, 4]) == 0.0
    assert auroc([1, 2], [1, 2]) == 0.5
    assert auroc([1.0], [None]) == 1.0
    assert math.isnan(auroc([], [1]))


def test_quantiles_and_top_of():
    q = quantiles([None, 0.0, 10.0])
    assert q["q00"] == 0.0 and q["q50"] == 5.0 and q["q100"] == 10.0 and q["n_none"] == 1
    assert top_of([{"score": 3.0}, {"score": 1.0}]) == 3.0
    assert top_of([]) is None
    with pytest.raises(ValueError):
        top_of([{"score": 1.0}, {"score": 3.0}])


def test_validate_offtopic_draft():
    text = "# comment\n\nunrelated | Why does bread go  stale in the fridge?\n" \
           "adjacent | What is dark energy made of?\nmoon | Who won the cup final?\n" \
           "unrelated | too short\nno separator here\n"
    rows, errors = parse_draft(text)
    assert rows[0] == {"line": 3, "tier": "unrelated", "question": "Why does bread go stale in the fridge?"}
    assert any("unknown tier 'moon'" in e for e in errors)
    assert any("line 6: question under 4" in e for e in errors)
    assert any("line 7: expected" in e for e in errors)


def test_validate_offtopic_counts_and_duplicates():
    rows = [{"line": i, "tier": t, "question": f"w{i}a w{i}b w{i}c w{i}d"}
            for i, t in enumerate(["unrelated"] * PER_TIER + ["adjacent"] * PER_TIER)]
    assert check(rows, final=True) == []
    assert any("tier adjacent" in e for e in check(rows[:-1], final=True))
    assert check(rows[:-1], final=False) == []
    dup = rows + [{"line": 99, "tier": "adjacent", "question": rows[0]["question"]}]
    assert any("near-duplicate" in e for e in check(dup, final=False))
    out = to_jsonl(rows).decode("utf-8").splitlines()
    assert json.loads(out[0]) == {"qid": "off-0001", "tier": "unrelated", "question": rows[0]["question"]}
    assert len(out) == 2 * PER_TIER
