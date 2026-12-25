"""Build the report from results/results.json: tables, statistical tests, plots and GIFs.

  python scripts/make_report.py
  python scripts/make_report.py --models random bc_mlp dp_state dp_image ppo --videos videos

Writes results/summary.csv, results/pairwise.csv, results/stats.md and assets/*.png|gif.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies import stats as S  # noqa: E402


def fmt_p(p: float) -> str:
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def write_stats_md(summary: pd.DataFrame, pairs: pd.DataFrame, let_s, let_c, path: Path):
    L = ["# Statistical comparison", "",
         "Score = max coverage/0.95 per episode; success = coverage > 95%. "
         "Same held-out seeds (100000+) for every method.", "",
         "| model | episodes | mean score [95% bootstrap CI] | CLD (score) | success [95% Wilson CI] | CLD (success) |",
         "|---|---|---|---|---|---|"]
    for m, r in summary.iterrows():
        L.append(f"| {m} | {int(r.episodes)} | {r.mean_score:.3f} [{r.score_ci_lo:.3f}, {r.score_ci_hi:.3f}] | "
                 f"{let_c[m]} | {r.success_rate:.2f} [{r.success_ci_lo:.2f}, {r.success_ci_hi:.2f}] | {let_s[m]} |")
    L += ["", "Methods sharing a letter are not significantly different (α = 0.05, Holm-corrected).", "",
          "## Pairwise tests", "",
          "| A | B | success A | success B | Barnard p | Barnard p (Holm) | score A | score B | Mann-Whitney p (Holm) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in pairs.itertuples():
        L.append(f"| {r.a} | {r.b} | {r.success_a:.2f} | {r.success_b:.2f} | {fmt_p(r.p_barnard)} | "
                 f"{fmt_p(r.p_barnard_holm)} | {r.score_a:.3f} | {r.score_b:.3f} | {fmt_p(r.p_mannwhitney_holm)} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def ppo_curves(log_csv: Path, out: Path):
    import matplotlib.pyplot as plt

    d = pd.read_csv(log_csv)
    L = d.dropna(subset=["score"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    x = L["timesteps"] / 1e6
    ax[0].plot(x, L["score"], alpha=0.25)
    ax[0].plot(x, L["score"].rolling(20, min_periods=1).mean())
    ax[0].set_title("PPO train score (max coverage/0.95)")
    ax[0].set_ylim(0, 1)
    ax[1].plot(x, L["success"], alpha=0.25, color="g")
    ax[1].plot(x, L["success"].rolling(20, min_periods=1).mean(), color="g")
    ax[1].set_title("PPO train success rate")
    ax[1].set_ylim(0, 1)
    dd = d.dropna(subset=["final_d_bg"])
    ax[2].plot(dd["timesteps"] / 1e6, dd["final_d_bg"].rolling(20, min_periods=1).mean(), label="block→goal, px")
    a2 = ax[2].twinx()
    a2.plot(dd["timesteps"] / 1e6, np.degrees(dd["final_ang"]).rolling(20, min_periods=1).mean(), "C2",
            label="angle error, °")
    ax[2].set_title("final block→goal distance (blue, px) / angle error (green, °)")
    for a in ax:
        a.set_xlabel("env steps, M")
        a.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def ppo_comparison(old_csv: Path, new_csv: Path, out: Path, hover: float = 0.93, gamma: float = 0.99):
    """Original vs fixed PPO reward: why hovering paid more, and what it did to training."""
    import matplotlib.pyplot as plt

    c_old, c_new, ink = "#f47230", "#257de0", "#666666"
    old, new = "original reward", "fixed reward"
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))

    # discounted return of the two options near the goal (shaping adds the same amount to both)
    ret = {old: (hover / (1 - gamma), 1 + 20), new: ((hover - 1) / (1 - gamma), 0 + 20)}
    for k, (name, c) in enumerate([(old, c_old), (new, c_new)]):
        xs = [k * 2.6, k * 2.6 + 1]
        ax[0].bar(xs, ret[name], width=0.9, color=c)
        for x, v in zip(xs, ret[name]):
            ax[0].annotate(f"{v:.0f}", (x, v), (0, 4 if v >= 0 else -4), textcoords="offset points",
                           ha="center", va="bottom" if v >= 0 else "top", color=ink)
    ax[0].axhline(0, color=ink, lw=0.8)
    ax[0].set_xticks([0, 1, 2.6, 3.6], ["hover", "finish"] * 2)
    ax[0].set_ylim(-18, 108)
    ax[0].set_title(f"Discounted return near the goal\n(computed, hovering at score {hover})")

    for csv, name, c in [(old_csv, old, c_old), (new_csv, new, c_new)]:
        d = pd.read_csv(csv)
        e = d[d["episodes"] > 0]
        x, w = e["timesteps"] / 1e6, e["episodes"].rolling(20, min_periods=1).sum()
        for a, col in [(ax[1], "success"), (ax[2], "score")]:   # episode-weighted rolling mean
            a.plot(x, (e[col] * e["episodes"]).rolling(20, min_periods=1).sum() / w, color=c, lw=2, label=name)
        # entropy of a 2-D Gaussian with equal stds -> std in px (MAX_DELTA = 60)
        std = np.exp(d["entropy"] / 2 - 0.5 * np.log(2 * np.pi * np.e)) * 60
        ax[3].plot(d["timesteps"] / 1e6, std, color=c, lw=2, label=name)
    ax[1].set_title("Training success rate\n(20-update mean)")
    ax[2].set_title("Training score\n(20-update mean)")
    ax[3].set_title("Action noise (policy std), px")
    ax[1].set_ylim(0, 1.02)
    ax[2].set_ylim(0, 1.02)
    ax[3].set_ylim(0)
    for a in ax[1:]:
        a.set_xlabel("env steps, M")
        a.grid(axis="y", color="#e1e0d9", lw=0.8)
    for a in ax:
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=120)


def pose_experiments(res: dict, errors_json: Path, out: Path):
    """Pose source (true / estimator v1 / v2 with synthetic data) x policy (DP-state / noisy-pose DP)."""
    import matplotlib.pyplot as plt

    groups = [("true pose", "dp_state", "dp_state_noisy"),
              ("estimator v1\n(demos only)", "dp_state_pose", "dp_state_noisy_pose"),
              ("estimator v2\n(+100 k synthetic)", "dp_state_pose_synth", "dp_state_noisy_pose_synth")]
    pols = [("DP-state", "#257de0"), ("DP-state trained on noisy poses", "#f47230")]
    ink, grid = "#666666", "#e1e0d9"
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.6))
    w = 0.36
    for j, (plab, c) in enumerate(pols):
        for i, g in enumerate(groups):
            k = g[1 + j]
            if k not in res:
                continue
            su = np.array([r["success"] for r in res[k]], bool)
            sc = np.array([r["score"] for r in res[k]])
            n, m = len(su), int(su.sum())
            lo, hi = S.wilson_ci(m, n)
            x = i + (j - 0.5) * w
            ax[0].bar(x, m / n, w * 0.92, color=c, label=plab if i == 0 else None)
            ax[0].errorbar(x, m / n, yerr=[[max(m / n - lo, 0)], [max(hi - m / n, 0)]], color=ink, capsize=3, lw=1.1)
            ax[0].text(x, hi + 0.02, f"{m}", ha="center", color=ink, fontsize=9.5)
            blo, bhi = S.bootstrap_ci(sc)
            ax[1].bar(x, sc.mean(), w * 0.92, color=c)
            ax[1].errorbar(x, sc.mean(), yerr=[[sc.mean() - blo], [bhi - sc.mean()]], color=ink, capsize=3, lw=1.1)
            ax[1].text(x, bhi + 0.015, f"{sc.mean():.2f}", ha="center", color=ink, fontsize=9.5)
    for a, t, top in [(ax[0], "Success rate, 100 held-out episodes\n(numbers = successes, Wilson 95% CI)", 0.7),
                      (ax[1], "Mean score (bootstrap 95% CI)", 1.08)]:
        a.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=9.5)
        a.set_ylim(0, top)
        a.set_title(t)
    ax[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    err = json.loads(errors_json.read_text(encoding="utf-8"))
    lines = [("val", "v1, held-out frames", "#f47230", "--"), ("closed_loop", "v1, closed loop", "#f47230", "-"),
             ("val_synth", "v2, held-out frames", "#00a888", "--"), ("closed_loop_synth", "v2, closed loop", "#00a888", "-")]
    for j, (key, unit, title) in enumerate([("pos_px", "px", "Block position error (log scale)"),
                                            ("ang_deg", "°", "Block angle error (log scale)")]):
        a = ax[2 + j]
        for part, lab, c, ls in lines:
            if part in err:
                x = np.sort(np.maximum(np.array(err[part][key]), 1e-3))
                a.plot(x, np.arange(1, len(x) + 1) / len(x), color=c, ls=ls, lw=2,
                       label=f"{lab}: median {np.median(x):.1f}, p90 {np.quantile(x, 0.9):.1f} {unit}")
        a.set_xscale("log")
        a.set_xlim(0.1, 200)
        a.axvline(10, color=grid, lw=1)
        a.set_ylim(0, 1.02)
        a.set_xlabel(f"error, {unit}")
        a.set_ylabel("fraction of frames ≤ error")
        a.set_title(title)
        a.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    for a in ax:
        a.grid(axis="y", color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def vision_comparison(res: dict, errors_json: Path, out: Path):
    """True state vs modular (pose estimator + state policy) vs end-to-end image policy."""
    import matplotlib.pyplot as plt

    methods = [("dp_state", "true state\n(DP-state)", "#257de0"),
               ("dp_state_pose", "pose estimator\n+ DP-state (modular)", "#f47230"),
               ("dp_image", "end-to-end\nimage DP", "#00b894")]
    methods = [m for m in methods if m[0] in res]
    ink, grid = "#666666", "#e1e0d9"
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1.1, 1.1, 1, 1]})
    for i, (k, lab, c) in enumerate(methods):
        su = np.array([r["success"] for r in res[k]], bool)
        n, m = len(su), int(su.sum())
        lo, hi = S.wilson_ci(m, n)
        ax[0].bar(i, m / n, color=c, width=0.62)
        ax[0].errorbar(i, m / n, yerr=[[max(m / n - lo, 0)], [max(hi - m / n, 0)]], color=ink, capsize=4, lw=1.2)
        ax[0].text(i, hi + 0.03, f"{m}/{n}", ha="center", color=ink, fontsize=10)
        sc = np.array([r["score"] for r in res[k]])
        rng = np.random.default_rng(i)
        ax[1].scatter(i + rng.uniform(-0.16, 0.16, n), sc, s=9, color=c, alpha=0.55, lw=0)
        ax[1].hlines(sc.mean(), i - 0.28, i + 0.28, color="#191919", lw=2)
    for a, t in [(ax[0], "Success rate (Wilson 95% CI)"), (ax[1], "Score per episode (black = mean)")]:
        a.set_xticks(range(len(methods)), [m[1] for m in methods], fontsize=9.5)
        a.set_ylim(0, 1.08)
        a.set_title(t)
    err = json.loads(errors_json.read_text(encoding="utf-8"))
    for j, (key, unit, title, cap) in enumerate([("pos_px", "px", "Pose estimator: block position error", 60),
                                                 ("ang_deg", "°", "Pose estimator: block angle error", 60)]):
        a = ax[2 + j]
        for part, lab, c, ls in [("val", "held-out dataset frames", "#191919", "-"),
                                 ("closed_loop", "closed loop (policy drives)", "#f47230", "-")]:
            if part not in err:
                continue
            x = np.sort(np.array(err[part][key]))
            a.plot(x, np.arange(1, len(x) + 1) / len(x), color=c, lw=2, ls=ls,
                   label=f"{lab}: median {np.median(x):.1f} {unit}")
        a.set_xlim(0, cap)
        a.set_ylim(0, 1.02)
        a.set_xlabel(f"error, {unit}")
        a.set_ylabel("fraction of frames ≤ error")
        a.set_title(title)
        a.legend(frameon=False, fontsize=9, loc="lower right")
    for a in ax:
        a.grid(axis="y", color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


PHYS_MODELS = [("ppo_dr", "PPO + domain rand.", "#257de0", "o"), ("ppo_fixed", "PPO (fixed reward)", "#f47230", "s"),
               ("dp_state", "Diffusion Policy", "#00b894", "^"), ("fm_state", "Flow Matching", "#f2a600", "D"),
               ("bc_mlp", "BC-MLP", "#ee7fac", "v")]
PHYS_LABELS = {"glide": "glide (velocity kept per 0.1 s)", "friction": "pusher-T friction",
               "k_p": "PD gain k_p (pusher stiffness)", "k_v": "PD gain k_v (pusher damping)",
               "inertia": "moment of inertia, x nominal", "cog_dx": "centre-of-gravity shift, px"}


def physics_robustness(res: dict, phys_dir: Path, out: Path):
    """Success under changed physics: nominal / randomized / wider box, then a one-factor sweep."""
    import matplotlib.pyplot as plt
    from pusht_policies import physics as P

    ink, grid = "#666666", "#e1e0d9"
    models = [m for m in PHYS_MODELS if (phys_dir / f"{m[0]}.json").exists() and m[0] in res]
    data = {m[0]: json.loads((phys_dir / f"{m[0]}.json").read_text(encoding="utf-8")) for m in models}
    rate = lambda eps: (sum(e["success"] for e in eps), len(eps))

    fig = plt.figure(figsize=(20, 9))
    gs = fig.add_gridspec(2, 4)
    a0 = fig.add_subplot(gs[0, :2])
    sets = [("nominal", "nominal physics\n(100 episodes)"), ("random", "randomized, PPO-DR box\n(100 episodes)"),
            ("wide", "randomized, wider box\n(100 episodes)")]
    w = 0.8 / len(models)
    for j, (m, lab, c, _) in enumerate(models):
        for i, (s, _) in enumerate(sets):
            k, n = rate(res[m] if s == "nominal" else data[m].get(s, []))
            if not n:
                continue
            lo, hi = S.wilson_ci(k, n)
            x = i + (j - (len(models) - 1) / 2) * w
            a0.bar(x, k / n, width=w - 0.02, color=c, label=lab if i == 0 else None)
            a0.errorbar(x, k / n, yerr=[[max(k / n - lo, 0)], [max(hi - k / n, 0)]], color=ink, capsize=2, lw=1)
            a0.text(x, hi + 0.02, f"{k}", ha="center", fontsize=8, color=ink)
    a0.set_xticks(range(len(sets)), [s[1] for s in sets])
    a0.set_ylim(0, 1.1)
    a0.set_ylabel("success rate (95% Wilson CI)")
    a0.set_title("Success rate: nominal vs randomized physics (numbers = successes)")

    order = ["glide", "k_p", "k_v", "friction", "inertia", "cog_dx"]
    cells = [gs[0, 2], gs[0, 3], gs[1, 0], gs[1, 1], gs[1, 2], gs[1, 3]]
    for prm, cell in zip(order, cells):
        a = fig.add_subplot(cell)
        for m, lab, c, mk in models:
            xs, ys = [], []
            for v in P.SWEEP[prm]:
                eps = res[m][:50] if v == P.NOMINAL[prm] else data[m].get(f"{prm}={v:g}", [])
                if eps:
                    k, n = rate(eps)
                    xs.append(v); ys.append(k / n)
            a.plot(xs, ys, color=c, lw=2, marker=mk, ms=7, mec="white", mew=1.2, label=lab)
        a.axvline(P.NOMINAL[prm], color=ink, lw=0.8, ls=":")
        if prm in P.TRAIN_RANGES:
            a.axvspan(*P.TRAIN_RANGES[prm], color="#efefef", zorder=0)
        a.set_xlabel(PHYS_LABELS[prm])
        a.set_ylim(-0.03, 1.05)
        a.set_title(f"one factor: {prm}  (50 episodes / point)", fontsize=10)
        if prm == "inertia":
            a.set_xscale("log")
            a.set_xticks(P.SWEEP[prm], [f"{v:g}" for v in P.SWEEP[prm]])
            a.minorticks_off()
    for a in fig.axes:
        a.set_axisbelow(True)
        a.grid(axis="y", color=grid, lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(*a0.get_legend_handles_labels(), loc="lower center", ncol=len(models), frameon=False)
    fig.text(0.01, 0.02, "sweep panels: dotted line = nominal value, grey band = PPO-DR training range",
             ha="left", fontsize=9, color=ink)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=110)


def loss_curves(loss_files: dict[str, list[float]], out: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for n, l in loss_files.items():
        ax.plot(range(1, len(l) + 1), l, label=n)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss (EMA not applied)")
    ax.set_title("Training loss (MSE on actions for BC, on noise for DP)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def side_by_side_gif(videos: dict[str, Path], out: Path, size: int = 224, fps: int = 10, max_frames: int = 160):
    """Tile several mp4 rollouts horizontally with a label above each; pad with the last frame."""
    import cv2
    import imageio.v2 as imageio
    from PIL import Image

    clips = {}
    for label, v in videos.items():
        r = imageio.get_reader(v)
        clips[label] = [cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in r]
        r.close()
    n = min(max(len(c) for c in clips.values()), max_frames)
    frames = []
    for i in range(n):
        tiles = []
        for label, c in clips.items():
            f = c[min(i, len(c) - 1)].copy()
            bar = np.full((28, size, 3), 255, np.uint8)
            cv2.putText(bar, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
            tiles.append(np.vstack([bar, f]))
            tiles.append(np.full((size + 28, 4, 3), 255, np.uint8))
        frames.append(np.hstack(tiles[:-1]))
    pal = Image.fromarray(frames[len(frames) // 2]).quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    imgs = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/results.json")
    p.add_argument("--models", nargs="*", help="subset / order of models (default: all)")
    p.add_argument("--videos", default="videos", help="mp4 dir for GIFs (skipped if missing)")
    p.add_argument("--gif-seed", type=int, default=100000)
    p.add_argument("--gif-models", nargs="*", default=["bc_mlp", "dp_state", "ppo", "ppo_fixed"])
    p.add_argument("--ppo-log", default="results/ppo_log.csv")
    p.add_argument("--ppo-fixed-log", default="results/ppo_fixed_log.csv")
    p.add_argument("--pose-errors", default="results/pose_errors.json")
    p.add_argument("--losses", default="results/losses.json")
    p.add_argument("--physics-dir", default="results/physics")
    p.add_argument("--assets", default="assets")
    a = p.parse_args()

    res = json.loads(Path(a.results).read_text())
    if a.models:
        res = {m: res[m] for m in a.models}
    out_r, out_a = Path(a.results).parent, Path(a.assets)
    out_a.mkdir(parents=True, exist_ok=True)

    summary = S.summary_table(res)
    pairs = S.pairwise_tests(res)
    means = summary["mean_score"].to_dict()
    let_c = S.letters_from_pairs(pairs, "p_mannwhitney_holm", means)
    let_s = S.letters_from_pairs(pairs, "p_barnard_holm", summary["success_rate"].to_dict())
    summary.round(4).to_csv(out_r / "summary.csv")
    pairs.round(6).to_csv(out_r / "pairwise.csv", index=False)
    write_stats_md(summary, pairs, let_s, let_c, out_r / "stats.md")
    print(summary.round(3).to_string())
    print(pairs[["a", "b", "p_barnard_holm", "p_mannwhitney_holm"]].round(4).to_string(index=False))

    S.violin_plot(res, out_a / "violin.png", let_c)
    S.success_plot(res, out_a / "success.png", let_s)
    if Path(a.ppo_log).exists():
        ppo_curves(Path(a.ppo_log), out_a / "ppo_curves.png")
    if Path(a.ppo_log).exists() and Path(a.ppo_fixed_log).exists():
        ppo_comparison(Path(a.ppo_log), Path(a.ppo_fixed_log), out_a / "ppo_comparison.png")
    if "dp_state_pose_synth" in res and Path(a.pose_errors).exists():
        pose_experiments(res, Path(a.pose_errors), out_a / "pose_experiments.png")
    if "dp_state_pose" in res and Path(a.pose_errors).exists():
        vision_comparison(res, Path(a.pose_errors), out_a / "vision_comparison.png")
    if Path(a.physics_dir).is_dir():
        physics_robustness(res, Path(a.physics_dir), out_a / "physics_robustness.png")
    if Path(a.losses).exists():
        loss_curves(json.loads(Path(a.losses).read_text()), out_a / "loss_curves.png")

    vdir = Path(a.videos)
    if vdir.is_dir():
        vids = {m: vdir / f"{m}_seed{a.gif_seed}.mp4" for m in a.gif_models}
        vids = {m: v for m, v in vids.items() if v.exists()}
        if len(vids) >= 2:
            side_by_side_gif(vids, out_a / "rollouts.gif")
            print("wrote", out_a / "rollouts.gif")
    print("report written to", out_r, "and", out_a)
