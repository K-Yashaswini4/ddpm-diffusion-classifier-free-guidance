import json, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ddpm import load_moons
X, y = load_moons()
S = torch.load("results/samples.pt"); M = json.load(open("results/metrics.json"))
fig, ax = plt.subplots(1, 5, figsize=(17, 3.4))
n = 1200
ax[0].scatter(X[:n, 0], X[:n, 1], s=1.2, c=["#4C72B0" if v == 0 else "#DD8452" for v in y[:n]]); ax[0].set_title("Real data")
u = S["uncond"][:n]; ax[1].scatter(u[:, 0], u[:, 1], s=1.2, c="#555555", alpha=0.6); ax[1].set_title(f'Unconditional samples ({M["samples"]["model"]["precision"]:.0%} on-manifold)', fontsize=10)
ax[2].scatter(S["class0"][:600, 0], S["class0"][:600, 1], s=1.2, c="#4C72B0", label="y=0")
ax[2].scatter(S["class1"][:600, 0], S["class1"][:600, 1], s=1.2, c="#DD8452", label="y=1")
ax[2].set_title("CFG samples (s = 2)"); ax[2].legend(markerscale=4, fontsize=8, loc="lower left")
for a in ax[:3]:
    a.set_xlim(-1.3, 1.3); a.set_ylim(-1.3, 1.3); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
st = M["steps"]; ax[3].plot([r["T"] for r in st], [r["sliced_w2"] for r in st], "o-", c="#333")
ax[3].axhline(M["samples"]["real_data_reference"]["sliced_w2"], ls="--", c="#4C72B0", lw=1, label="real-data floor")
ax[3].set_xlabel("diffusion steps T"); ax[3].set_ylabel("sliced W2 ↓"); ax[3].set_title("Sample quality vs T"); ax[3].legend(fontsize=8)
g = M["guidance"]["sweep"]; ax[4].plot([r["guidance_scale"] for r in g], [r["class_sliced_w2"] for r in g], "o-", c="#333")
ax[4].set_xlabel("guidance scale s"); ax[4].set_ylabel("per-class sliced W2 ↓"); ax[4].set_title("Guidance vs fidelity")
plt.tight_layout(); plt.savefig("results/ddpm_results.png", dpi=72)
