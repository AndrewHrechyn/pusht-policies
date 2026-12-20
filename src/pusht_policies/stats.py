"""Statistics for comparing robot policies.

* success rate: Wilson 95% CI, pairwise Barnard exact test (better power than Fisher for
  2x2 tables with fixed sample sizes);
* score (max coverage per episode, bounded and often bimodal): bootstrap CI of the mean,
  pairwise two-sided Mann-Whitney U;
* Holm correction across all pairs, compact letter display (CLD): methods that share a letter
  are not significantly different.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def bootstrap_ci(x, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n_boot, len(x))).mean(1)
    return (float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2)))


def barnard(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Barnard exact test p-value for success counts k1/n1 vs k2/n2."""
    if k1 + k2 == 0 or k1 + k2 == n1 + n2:
        return 1.0  # identical degenerate rates, nothing to test
    table = np.array([[k1, k2], [n1 - k1, n2 - k2]])
    return float(stats.barnard_exact(table, alternative="two-sided").pvalue)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def _arrays(results: dict[str, list[dict]]):
    sc = {k: np.array([r["score"] for r in v], float) for k, v in results.items()}
    su = {k: np.array([r["success"] for r in v], bool) for k, v in results.items()}
    return sc, su


def summary_table(results: dict[str, list[dict]]) -> pd.DataFrame:
    sc, su = _arrays(results)
    rows = []
    for k in results:
        lo, hi = bootstrap_ci(sc[k])
        wl, wh = wilson_ci(int(su[k].sum()), len(su[k]))
        rows.append({"model": k, "episodes": len(sc[k]), "mean_score": sc[k].mean(),
                     "score_ci_lo": lo, "score_ci_hi": hi, "median_score": float(np.median(sc[k])),
                     "success_rate": su[k].mean(), "success_ci_lo": wl, "success_ci_hi": wh})
    return pd.DataFrame(rows).set_index("model")


def pairwise_tests(results: dict[str, list[dict]]) -> pd.DataFrame:
    sc, su = _arrays(results)
    rows = []
    for a, b in combinations(results, 2):
        p_s = barnard(int(su[a].sum()), len(su[a]), int(su[b].sum()), len(su[b]))
        p_c = float(stats.mannwhitneyu(sc[a], sc[b], alternative="two-sided").pvalue)
        rows.append({"a": a, "b": b, "success_a": su[a].mean(), "success_b": su[b].mean(),
                     "p_barnard": p_s, "score_a": sc[a].mean(), "score_b": sc[b].mean(), "p_mannwhitney": p_c})
    df = pd.DataFrame(rows)
    df["p_barnard_holm"] = holm(df["p_barnard"].tolist())
    df["p_mannwhitney_holm"] = holm(df["p_mannwhitney"].tolist())
    return df


def cld(names: list[str], means: dict[str, float], significant: set[frozenset]) -> dict[str, str]:
    """Compact letter display via insert-and-absorb (Piepho, 2004).

    `significant` holds frozenset({a, b}) for every significantly different pair.
    Letter 'a' goes to the group containing the best method.
    """
    cols = [set(names)]
    for pair in significant:
        a, b = tuple(pair)
        new = []
        for c in cols:
            if a in c and b in c:
                new += [c - {a}, c - {b}]
            else:
                new.append(c)
        # absorb: drop columns contained in another column
        new = [c for i, c in enumerate(new)
               if c and not any((c < d) or (c == d and j < i) for j, d in enumerate(new) if j != i)]
        cols = new
    cols.sort(key=lambda c: -max(means[n] for n in c))
    letters = {n: "" for n in names}
    for i, c in enumerate(cols):
        for n in c:
            letters[n] += "abcdefghijklmnopqrstuvwxyz"[i]
    return letters


def letters_from_pairs(pairs: pd.DataFrame, p_col: str, means: dict[str, float], alpha=0.05) -> dict[str, str]:
    sig = {frozenset((r.a, r.b)) for r in pairs.itertuples() if getattr(r, p_col) < alpha}
    return cld(list(means), means, sig)


# ---------------------------------------------------------------- plots

def violin_plot(results: dict[str, list[dict]], path=None, letters: dict[str, str] | None = None,
                title="Score per episode (max coverage / 0.95)"):
    import matplotlib.pyplot as plt

    sc, _ = _arrays(results)
    names = list(results)
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 4.2))
    parts = ax.violinplot([sc[n] for n in names], showmeans=False, showmedians=False, showextrema=False,
                          bw_method=0.2)
    for p in parts["bodies"]:
        p.set_facecolor("#4C72B0")
        p.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, n in enumerate(names, 1):
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(sc[n])), sc[n], s=6, color="#2b2b2b", alpha=0.5, zorder=3)
        ax.hlines(sc[n].mean(), i - 0.25, i + 0.25, color="#C44E52", lw=2, zorder=4)
        if letters:
            ax.text(i, 1.06, letters[n], ha="center", fontsize=11, fontweight="bold")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xticks(range(1, len(names) + 1), names)
    ax.set_ylim(-0.03, 1.12)
    ax.set_ylabel("score")
    ax.set_title(title + ("\nred = mean; letters: CLD, Mann-Whitney + Holm, α=0.05" if letters else ""))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def success_plot(results: dict[str, list[dict]], path=None, letters: dict[str, str] | None = None):
    import matplotlib.pyplot as plt

    _, su = _arrays(results)
    names = list(results)
    rates = [su[n].mean() for n in names]
    ci = [wilson_ci(int(su[n].sum()), len(su[n])) for n in names]
    err = np.clip([[r - lo for r, (lo, _) in zip(rates, ci)], [hi - r for r, (_, hi) in zip(rates, ci)]], 0, None)  # float rounding at 0% / 100%
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 2, 4.2))
    ax.bar(names, rates, yerr=err, capsize=4, color="#55A868", alpha=0.8)
    for i, n in enumerate(names):
        lab = f"{int(su[n].sum())}/{len(su[n])}" + (f"  {letters[n]}" if letters else "")
        ax.text(i, ci[i][1] + 0.02, lab, ha="center", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("success rate (coverage > 95%)")
    ax.set_title("Success rate, Wilson 95% CI" + ("; letters: CLD, Barnard + Holm" if letters else ""))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig
