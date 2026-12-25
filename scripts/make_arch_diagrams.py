"""Architecture diagrams (SVG) for the README; sizes follow src/pusht_policies.

  python scripts/make_arch_diagrams.py     # writes assets/arch_*.svg
"""
import sys
from pathlib import Path
from html import escape

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "assets"
INK, INK2, LINE = "#191919", "#666666", "#9a9a9a"
BLUE, BLUE_BG = "#257de0", "#e8f1fc"
ORANGE, ORANGE_BG = "#f47230", "#fdeee6"
AQUA, AQUA_BG = "#00a888", "#e3f5f1"
GRAY_BG = "#f4f4f2"
FONT = "Segoe UI, Helvetica, Arial, sans-serif"


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.el = w, h, []

    def box(self, x, y, w, h, lines, fill=GRAY_BG, stroke=LINE, bold_first=True, size=13, rx=8):
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        n = len(lines)
        lh = size + 4
        y0 = y + h / 2 - (n - 1) * lh / 2 + size * 0.35
        for i, t in enumerate(lines):
            wgt = "600" if (i == 0 and bold_first) else "400"
            col = INK if i == 0 else INK2
            sz = size if i == 0 else size - 1
            self.el.append(f'<text x="{x + w / 2}" y="{y0 + i * lh}" text-anchor="middle" font-size="{sz}" font-weight="{wgt}" fill="{col}">{escape(t)}</text>')

    def text(self, x, y, t, size=12, col=INK2, anchor="start", weight="400", italic=False):
        st = ' font-style="italic"' if italic else ""
        self.el.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{col}"{st}>{escape(t)}</text>')

    def arrow(self, pts, col=INK2, dash=False, width=1.6):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        da = ' stroke-dasharray="5,4"' if dash else ""
        mk = {INK2: "a", BLUE: "b", ORANGE: "o", AQUA: "q"}[col]
        self.el.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width}"{da} marker-end="url(#{mk})"/>')

    def group(self, x, y, w, h, label, col=LINE):
        self.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="none" stroke="{col}" stroke-width="1.2" stroke-dasharray="6,4"/>')
        self.text(x + 12, y + 18, label, 12, col, weight="600")

    def save(self, path, title):
        mk = "".join(
            f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for i, c in [("a", INK2), ("b", BLUE), ("o", ORANGE), ("q", AQUA)])
        body = "\n".join(self.el)
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>'
            f'<defs>{mk}</defs><rect width="100%" height="100%" fill="#ffffff" rx="10"/>\n{body}\n</svg>\n',
            encoding="utf-8")


# ---------------------------------------------------------------- BC-MLP
s = SVG(980, 250)
s.text(24, 34, "BC-MLP: explicit behaviour cloning (0.8 M params)", 17, INK, weight="700")
y, h = 80, 92
s.box(24, y, 170, h, ["Observation", "2 frames × 5-D state", "agent x, y · block x, y, θ", "→ 10-D"], BLUE_BG, BLUE)
s.group(226, y - 26, 420, h + 40, "× 4 hidden layers", INK2)
for k, lab in enumerate(["Linear 512", "LayerNorm", "Mish", "Dropout 0.1"]):
    s.box(242 + k * 100, y + 18, 88, 56, [lab], "#ffffff", LINE, size=13)
    if k:
        s.arrow([(242 + k * 100 - 12, y + 46), (242 + k * 100 - 1, y + 46)])
s.box(680, y, 120, h, ["Linear", "512 → 32"], "#ffffff", LINE)
s.box(834, y, 122, h, ["Action chunk", "16 steps × (x, y)", "agent targets"], ORANGE_BG, ORANGE)
s.arrow([(194, y + h / 2), (240, y + h / 2)])
s.arrow([(646, y + h / 2), (678, y + h / 2)])
s.arrow([(800, y + h / 2), (832, y + h / 2)])
s.text(24, 220, "Loss: MSE to the expert action chunk. One output per observation, so when experts go around the T on both sides",
       12.5, INK2)
s.text(24, 238, "the optimum is their average: the reason this model gets 0 successes.", 12.5, INK2)
s.save(OUT / "arch_bc_mlp.svg", "BC-MLP architecture")

# ---------------------------------------------------------------- DP / FM
s = SVG(1100, 750)
s.text(24, 34, "Diffusion Policy and Flow Matching: same encoder and conditional 1-D U-Net, different objective and sampler", 17, INK, weight="700")
s.text(24, 56, "state: 63 M params · image: 89 M params (ResNet-18 included)", 12.5, INK2)

# conditioning column
s.group(20, 74, 330, 350, "Conditioning vector c", INK2)
s.box(36, 104, 298, 64, ["State encoder", "2 frames × 5-D state → 10-D"], BLUE_BG, BLUE)
s.text(185, 188, "or", 12, INK2, "middle", italic=True)
s.box(36, 200, 298, 84, ["Image encoder", "2 frames 96×96 → crop 84×84 → ResNet-18", "(GroupNorm) → 512-D + agent x, y", "→ 2 × 514 = 1028-D"], BLUE_BG, BLUE)
s.text(185, 304, "+  (concatenated)", 12, INK2, "middle", italic=True)
s.box(36, 316, 298, 64, ["Step embedding", "t → sinusoidal 128 → MLP → 128-D"], "#ffffff", LINE)
s.text(185, 408, "c = [step embedding, observation encoding]", 12, BLUE, "middle", weight="600")

# U-Net: rows = time resolution, columns left to right
X0, bw, gap, bh = 380, 108, 12, 58
col = lambda k: X0 + k * (bw + gap)
R1, R2, R3 = 120, 214, 306
s.group(366, 74, 720, 350, "Conditional 1-D U-Net over the action chunk", INK2)
s.text(1076, 92, "time axis: 16 → 8 → 4 → 8 → 16 steps", 11.5, INK2, "end")
s.box(col(0), R1, bw, bh, ["Noisy chunk x", "16 × 2"], ORANGE_BG, ORANGE, size=12.5)
s.box(col(1), R1, bw, bh, ["ResBlock × 2", "256 ch · T 16"], "#ffffff", LINE, size=12.5)
s.box(col(1), R2, bw, bh, ["ResBlock × 2", "512 ch · T 8"], "#ffffff", LINE, size=12.5)
s.box(col(2), R3, bw, bh, ["ResBlock × 2", "1024 ch · T 4"], "#ffffff", LINE, size=12.5)
s.box(col(3), R3, bw, bh, ["Middle", "ResBlock × 2 · T 4"], "#ffffff", LINE, size=12.5)
s.box(col(4), R3, bw, bh, ["ResBlock × 2", "→ 512 ch · T 4"], "#ffffff", LINE, size=12.5)
s.box(col(5), R2, bw, bh, ["ResBlock × 2", "→ 256 ch · T 8"], "#ffffff", LINE, size=12.5)
s.box(col(5), R1, bw, bh, ["Prediction", "16 × 2", "ε (DP) / v (FM)"], ORANGE_BG, ORANGE, size=12.5)
cx = lambda k: col(k) + bw / 2
s.arrow([(col(0) + bw, R1 + bh / 2), (col(1) - 2, R1 + bh / 2)], ORANGE)
s.arrow([(cx(1), R1 + bh), (cx(1), R2 - 2)])
s.text(cx(1) + 6, R1 + bh + 22, "↓ stride-2 conv", 11, INK2)
s.arrow([(cx(1), R2 + bh), (cx(1), R3 + bh / 2), (col(2) - 2, R3 + bh / 2)])
s.text(cx(1) + 6, R2 + bh + 22, "↓ stride-2 conv", 11, INK2)
s.arrow([(col(2) + bw, R3 + bh / 2), (col(3) - 2, R3 + bh / 2)])
s.arrow([(col(3) + bw, R3 + bh / 2), (col(4) - 2, R3 + bh / 2)])
s.arrow([(col(4) + bw, R3 + bh / 2), (cx(5), R3 + bh / 2), (cx(5), R2 + bh + 2)])
s.text(cx(5) - 6, R3 - 10, "transposed conv ↑", 11, INK2, "end")
s.arrow([(cx(5), R2), (cx(5), R1 + bh + 2)])
s.text(cx(5) - 6, R2 - 26, "transposed conv,", 11, INK2, "end")
s.text(cx(5) - 6, R2 - 12, "conv k5, conv 1×1 ↑", 11, INK2, "end")
# skips
s.arrow([(col(1) + bw, R2 + bh / 2), (col(5) - 2, R2 + bh / 2)], INK2, dash=True)
s.text((col(1) + bw + col(5)) / 2, R2 + bh / 2 - 7, "skip: concat 512 ch", 11, INK2, "middle")
s.arrow([(cx(2), R3 + bh), (cx(2), R3 + bh + 16), (cx(4), R3 + bh + 16), (cx(4), R3 + bh + 2)], INK2, dash=True)
s.text(cx(3), R3 + bh + 30, "skip: concat 1024 ch", 11, INK2, "middle")
# c -> unet
s.arrow([(334, 248), (col(0) - 4, 248)], BLUE, width=2)
for i, t in enumerate(["c → FiLM in", "every ResBlock:", "per-channel", "scale and bias"]):
    s.text(col(0), 272 + i * 15, t, 11, BLUE)
s.text(col(0), 410, "ResBlock = conv k5 · GroupNorm · Mish → FiLM(c) → conv k5 · GroupNorm · Mish, + residual", 11.5, INK2)

# objective / sampler panels
py = 446
s.box(20, py, 525, 200, [""], BLUE_BG, BLUE)
s.text(40, py + 30, "Diffusion Policy (DDPM training, DDIM sampling)", 15, INK, weight="700")
for i, t in enumerate([
        "Train: pick step t ∈ {0..99} (cosine schedule), add noise ε:",
        "          x = √ᾱ_t · a + √(1 − ᾱ_t) · ε",
        "          loss = ‖ U-Net(x, t, c) − ε ‖²    (predict the noise)",
        "Sample: start from pure noise, 16 deterministic DDIM steps,",
        "          x₀ estimate clipped to [−1, 1] at every step"]):
    s.text(40, py + 62 + i * 25, t, 13, INK if i in (1, 2) else INK2)

s.box(555, py, 525, 200, [""], AQUA_BG, AQUA)
s.text(575, py + 30, "Flow Matching (rectified flow)", 15, INK, weight="700")
for i, t in enumerate([
        "Train: pick t ~ U[0, 1], noise n, move on a straight line:",
        "          x = (1 − t) · n + t · a",
        "          loss = ‖ U-Net(x, t, c) − (a − n) ‖²    (predict the velocity)",
        "Sample: start from pure noise, integrate dx/dt = v",
        "          with 10 Euler steps from t = 0 to t = 1"]):
    s.text(575, py + 62 + i * 25, t, 13, INK if i in (1, 2) else INK2)

s.box(20, 666, 1060, 60, ["Output: action chunk 16 × (x, y) agent targets, normalised to [−1, 1]",
                          "the robot executes the first 8, then observes again and re-plans (receding horizon)"], ORANGE_BG, ORANGE)
s.save(OUT / "arch_unet_policies.svg", "Diffusion Policy and Flow Matching architecture")

# ---------------------------------------------------------------- PPO
s = SVG(1000, 430)
s.text(24, 34, "PPO: actor-critic trained from reward only, no expert data (0.14 M params)", 17, INK, weight="700")
y = 120
s.box(24, y, 170, 110, ["Observation", "states s(t−1), s(t)", "→ 20 features:", "relative positions,", "sin / cos angles, deltas"], BLUE_BG, BLUE)
s.box(226, y + 20, 130, 70, ["RunningNorm", "online mean / std"], "#ffffff", LINE)
s.arrow([(194, y + 55), (224, y + 55)])
# actor
s.box(394, 66, 300, 70, ["Actor MLP", "Linear 256 · tanh · Linear 256 · tanh · Linear 2"], "#ffffff", LINE)
s.box(394, 216, 300, 70, ["Critic MLP", "Linear 256 · tanh · Linear 256 · tanh · Linear 1"], "#ffffff", LINE)
s.arrow([(356, y + 55), (374, y + 55), (374, 101), (392, 101)])
s.arrow([(374, y + 55), (374, 251), (392, 251)])
s.box(730, 52, 246, 98, ["Gaussian policy", "mean μ (2-D) + learned log σ", "sample (train) / μ (eval)", "→ offset × 60 px + agent pos"], ORANGE_BG, ORANGE)
s.arrow([(694, 101), (728, 101)], ORANGE)
s.box(730, 216, 246, 70, ["Value V(s)", "baseline for GAE (λ = 0.95)"], "#ffffff", LINE)
s.arrow([(694, 251), (728, 251)])
s.box(24, 318, 952, 92, [""], GRAY_BG, LINE)
s.text(44, 346, "Training signal", 14, INK, weight="700")
s.text(44, 370, "reward = (coverage / 0.95 − 1) + 10 · potential-based shaping (block → goal distance, angle, agent → block) + 20 · success", 12.5, INK)
s.text(44, 394, "176 parallel simulators · 128-step rollouts · clipped objective (0.2) · γ = 0.99 · entropy bonus 0.01 → 0 · 30 M env steps", 12.5, INK2)
s.save(OUT / "arch_ppo.svg", "PPO architecture")

# ---------------------------------------------------------------- modular vision
s = SVG(1100, 470)
s.text(24, 34, "Modular vision: a pose estimator reads the block pose, the state policy acts on it", 17, INK, weight="700")
s.text(24, 56, "pose estimator: 11 M params (ResNet-18) · policy: DP-state, 63 M params, unchanged or trained on noisy poses", 12.5, INK2)
y, h = 96, 110
s.box(24, y, 150, h, ["Camera frame", "96 × 96 RGB", "(rendered)"], BLUE_BG, BLUE)
s.box(206, y, 200, h, ["ResNet-18", "BatchNorm → GroupNorm", "from scratch", "→ 512-D"], "#ffffff", LINE)
s.box(438, y, 150, h, ["Linear 512 → 4", "x, y, sin θ, cos θ", "of the block"], "#ffffff", LINE)
s.box(620, y, 150, h, ["Block pose", "x, y in px", "θ = atan2(sin, cos)"], AQUA_BG, AQUA)
s.box(802, y, 130, h, ["DP-state", "frozen policy", "(see U-Net diagram)"], "#ffffff", LINE)
s.box(964, y, 112, h, ["Action chunk", "16 × (x, y)", "execute 8"], ORANGE_BG, ORANGE)
for x0, x1 in [(174, 204), (406, 436), (588, 618), (770, 800), (932, 962)]:
    s.arrow([(x0, y + h / 2), (x1, y + h / 2)])
s.box(620, 236, 150, 52, ["Agent x, y", "proprioception"], BLUE_BG, BLUE)
s.arrow([(770, 262), (786, 262), (786, y + h - 18), (800, y + h - 18)])
s.text(796, 262, "input: 2 frames × [agent x, y, block x, y, θ]", 11, INK2)

s.box(24, 316, 520, 134, [""], GRAY_BG, LINE)
s.text(44, 344, "Training the pose estimator", 14, INK, weight="700")
for i, t in enumerate(["MSE on (x / 256 − 1, y / 256 − 1, sin θ, cos θ), labels from the simulator state",
                       "v1: 23 k demonstration frames, 60 epochs",
                       "v2: + 100 k renders of random states (agent near the block half of",
                       "      the time), 30 epochs; validation on held-out demonstration episodes"]):
    s.text(44, 370 + i * 22, t, 12.5, INK if i == 0 else INK2)
s.box(556, 316, 520, 134, [""], GRAY_BG, LINE)
s.text(576, 344, "Training the policy (optional): noisy poses", 14, INK, weight="700")
for i, t in enumerate(["DP-state trained as usual, but the block pose in each observation frame",
                       "gets Gaussian noise: σ = 3 px, 1.5° (80% of frames)",
                       "or σ = 25 px, 20° (20%, imitates the estimator's error tail);",
                       "actions stay clean, so the policy learns to tolerate a wrong pose"]):
    s.text(576, 370 + i * 22, t, 12.5, INK if i == 0 else INK2)
s.save(OUT / "arch_pose_modular.svg", "Modular vision pipeline: pose estimator and state policy")
print("ok")
