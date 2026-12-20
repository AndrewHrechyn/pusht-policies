import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies import stats as S  # noqa: E402
from pusht_policies.data import Horizons, make_indices  # noqa: E402


def test_wilson_bounds():
    lo, hi = S.wilson_ci(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04
    lo, hi = S.wilson_ci(34, 100)
    assert lo < 0.34 < hi


def test_barnard_detects_big_difference_and_not_equal_rates():
    assert S.barnard(34, 100, 1, 100) < 1e-4
    assert S.barnard(10, 100, 10, 100) > 0.9
    assert S.barnard(0, 100, 0, 100) == 1.0


def test_holm_monotone_and_capped():
    adj = S.holm([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]
    assert max(S.holm([0.9, 0.8])) <= 1.0


def test_cld():
    means = {"a": 0.9, "b": 0.85, "c": 0.2}
    sig = {frozenset(("a", "c")), frozenset(("b", "c"))}
    let = S.cld(list(means), means, sig)
    assert let["a"] == let["b"] != let["c"]
    # chain: a~b, b~c, a!=c  ->  b gets two letters
    let = S.cld(list(means), means, {frozenset(("a", "c"))})
    assert len(let["b"]) == 2 and let["a"] != let["c"]


def test_pairwise_table():
    rng = np.random.default_rng(0)
    res = {m: [{"score": float(s), "success": bool(s > 0.95)} for s in rng.beta(a, 1, 60)]
           for m, a in [("good", 20), ("bad", 1)]}
    df = S.pairwise_tests(res)
    assert len(df) == 1 and df.p_mannwhitney_holm.iloc[0] < 1e-4


def test_make_indices_padding():
    ends = np.array([20, 50])
    h = Horizons(obs=2, pred=16, act=8)
    idx = make_indices(ends, h)
    # per episode: windows from -(obs-1) to L - pred + act - 1
    assert len(idx) == (20 - 16 + 8 + 1) + (30 - 16 + 8 + 1)
    assert idx[0] == (0, 20, -1) and idx[-1][0] == 20
