"""
Denoising Diffusion Probabilistic Models on 2-D data, with
classifier-free guidance and a training-free diffusion classifier.

Corrected reference implementation:
  * the denoiser is conditioned on the timestep (sinusoidal embedding),
  * the reverse step uses 1/sqrt(alpha_t) and the DDPM posterior variance,
  * classifier-free guidance uses a dedicated "null" label (not a real class),
  * ClassifierDDPM picks the class whose conditional denoiser best predicts the noise.

Usage
  python ddpm.py --experiment all          # run every experiment, write results/
  python ddpm.py --experiment samples      # unconditional + class-conditional samples
  python ddpm.py --experiment steps        # NLL vs number of diffusion steps T
  python ddpm.py --experiment guidance     # accuracy vs guidance scale
  python ddpm.py --experiment classify     # diffusion-based classification
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import make_moons


# --------------------------------------------------------------------------- #
# Noise schedules
# --------------------------------------------------------------------------- #
class NoiseScheduler:
    def __init__(self, num_timesteps=200, type="linear", beta_start=1e-4, beta_end=0.05):
        self.num_timesteps = num_timesteps
        self.type = type
        if type == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif type == "cosine":  # Nichol & Dhariwal (2021)
            s = 0.008
            steps = torch.arange(num_timesteps + 1, dtype=torch.float64) / num_timesteps
            f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
            betas = (1 - f[1:] / f[:-1]).clamp(max=0.999).float()
        elif type == "sigmoid":
            x = torch.linspace(-6, 6, num_timesteps)
            betas = beta_start + (beta_end - beta_start) * torch.sigmoid(x)
        else:
            raise NotImplementedError(type)

        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        alpha_bars_prev = torch.cat([torch.ones(1), self.alpha_bars[:-1]])
        # variance of q(x_{t-1} | x_t, x_0)
        self.posterior_var = betas * (1 - alpha_bars_prev) / (1 - self.alpha_bars)

    def add_noise(self, x0, t, noise):
        ab = self.alpha_bars[t].unsqueeze(-1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def __len__(self):
        return self.num_timesteps


# --------------------------------------------------------------------------- #
# Denoiser
# --------------------------------------------------------------------------- #
def timestep_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConditionalDDPM(nn.Module):
    """Noise-prediction MLP eps_theta(x_t, t, y).

    Label `num_classes` is the null label, so the same network is both the
    conditional and the unconditional model needed for classifier-free guidance.
    With num_classes=0 it is a plain unconditional DDPM.
    """

    def __init__(self, n_dim=2, n_steps=200, num_classes=2, hidden=256, t_dim=64):
        super().__init__()
        self.n_dim, self.n_steps, self.num_classes, self.t_dim = n_dim, n_steps, num_classes, t_dim
        self.label_emb = nn.Embedding(num_classes + 1, t_dim)
        self.net = nn.Sequential(
            nn.Linear(n_dim + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, n_dim),
        )

    @property
    def null_label(self):
        return self.num_classes

    def forward(self, x, t, y=None):
        if y is None:
            y = torch.full((x.shape[0],), self.null_label, dtype=torch.long)
        h = timestep_embedding(t, self.t_dim) + self.label_emb(y)
        return self.net(torch.cat([x, h], dim=-1))


def DDPM(n_dim=2, n_steps=200, **kw):
    """Unconditional DDPM (a ConditionalDDPM that only ever sees the null label)."""
    return ConditionalDDPM(n_dim=n_dim, n_steps=n_steps, num_classes=0, **kw)


# --------------------------------------------------------------------------- #
# Training and sampling
# --------------------------------------------------------------------------- #
def train(model, scheduler, X, y=None, steps=15000, batch_size=512, lr=1e-3, p_uncond=0.2, log_every=2500):
    """Standard DDPM objective E||eps - eps_theta(x_t, t, y)||^2.

    With labels, each label is replaced by the null label with probability
    `p_uncond`, which trains the unconditional model used by CFG.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, X.shape[0], (batch_size,))
        x0 = X[idx]
        t = torch.randint(0, scheduler.num_timesteps, (batch_size,))
        noise = torch.randn_like(x0)
        xt = scheduler.add_noise(x0, t, noise)
        if y is None:
            labels = None
        else:
            labels = y[idx].clone()
            drop = torch.rand(batch_size) < p_uncond
            labels[drop] = model.null_label
        loss = F.mse_loss(model(xt, t, labels), noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log_every and step % log_every == 0:
            print(f"  step {step:>5}/{steps}  loss {loss.item():.4f}")
    model.eval()
    return model


@torch.no_grad()
def sample(model, n_samples, scheduler, label=None, guidance_scale=0.0, x_T=None, return_intermediate=False):
    """Ancestral sampling. With `label` set, uses classifier-free guidance:
        eps = (1 + s) * eps(x, t, y) - s * eps(x, t, null)
    """
    x = torch.randn(n_samples, model.n_dim) if x_T is None else x_T.clone()
    y = None if label is None else torch.full((n_samples,), int(label), dtype=torch.long)
    traj = [x.clone()]
    for t in reversed(range(scheduler.num_timesteps)):
        tt = torch.full((n_samples,), t, dtype=torch.long)
        eps = model(x, tt)  # unconditional
        if y is not None:
            eps_c = model(x, tt, y)
            eps = (1 + guidance_scale) * eps_c - guidance_scale * eps
        a, ab, b = scheduler.alphas[t], scheduler.alpha_bars[t], scheduler.betas[t]
        mean = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
        x = mean + scheduler.posterior_var[t].sqrt() * torch.randn_like(x) if t > 0 else mean
        if return_intermediate:
            traj.append(x.clone())
    return traj if return_intermediate else x


def sampleCFG(model, n_samples, scheduler, guidance_scale, class_label):
    return sample(model, n_samples, scheduler, label=class_label, guidance_scale=guidance_scale)


# --------------------------------------------------------------------------- #
# Diffusion model as a classifier
# --------------------------------------------------------------------------- #
class ClassifierDDPM:
    """Training-free classifier: p(y|x) ∝ exp(-E_t,eps ||eps - eps_theta(x_t, t, y)||^2)."""

    def __init__(self, model, scheduler, n_trials=64, seed=0):
        self.model, self.scheduler, self.n_trials, self.seed = model, scheduler, n_trials, seed

    @torch.no_grad()
    def class_errors(self, x):
        g = torch.Generator().manual_seed(self.seed)
        T = self.scheduler.num_timesteps
        errs = torch.zeros(x.shape[0], self.model.num_classes)
        for _ in range(self.n_trials):
            t = torch.randint(0, T, (x.shape[0],), generator=g)
            noise = torch.randn(x.shape, generator=g)
            xt = self.scheduler.add_noise(x, t, noise)
            for c in range(self.model.num_classes):  # same (t, noise) for every class
                y = torch.full((x.shape[0],), c, dtype=torch.long)
                errs[:, c] += ((self.model(xt, t, y) - noise) ** 2).mean(-1)
        return errs / self.n_trials

    def predict_proba(self, x):
        return torch.softmax(-self.class_errors(x) * 50.0, dim=-1)

    def predict(self, x):
        return self.class_errors(x).argmin(dim=-1)

    def __call__(self, x):
        return self.predict(x)


# --------------------------------------------------------------------------- #
# Data and metrics
# --------------------------------------------------------------------------- #
def load_moons(n=8000, seed=42):
    X, y = make_moons(n_samples=n, noise=0.04, random_state=seed)
    X = torch.tensor(X, dtype=torch.float32)
    lo, hi = X.min(0).values, X.max(0).values
    return 2 * (X - lo) / (hi - lo) - 1, torch.tensor(y, dtype=torch.long)


@torch.no_grad()
def kde_nll(data, samples, temperature=0.1, chunk=500):
    """Negative log-likelihood of `samples` under a Gaussian KDE of `data`
    (same estimator as the course's utils.get_nll, vectorised)."""
    d = data.shape[1]
    log_coeff = -0.5 * d * math.log(2 * math.pi * temperature)
    out = []
    for s in samples.split(chunk):
        sq = torch.cdist(s, data) ** 2
        out.append(torch.logsumexp(-sq / (4 * temperature), dim=1) - math.log(data.shape[0]) + log_coeff)
    return -torch.logsumexp(torch.cat(out), 0).item() + math.log(samples.shape[0])


@torch.no_grad()
def sliced_wasserstein(a, b, n_proj=256, seed=0):
    """Sliced 2-Wasserstein distance between two point clouds (lower is better)."""
    g = torch.Generator().manual_seed(seed)
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    dirs = torch.randn(a.shape[1], n_proj, generator=g)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    pa, _ = (a @ dirs).sort(0)
    pb, _ = (b @ dirs).sort(0)
    return ((pa - pb) ** 2).mean().sqrt().item()


@torch.no_grad()
def precision(data, samples, radius=0.05):
    """Share of generated points lying within `radius` of a real data point."""
    return (torch.cdist(samples, data).min(1).values < radius).float().mean().item()


def quality(data, samples, reference):
    """kde_nll: course metric; sliced_w2: distance to held-out data;
    precision: share of samples on the data manifold (measured against `reference`)."""
    return {"kde_nll": kde_nll(data, samples), "sliced_w2": sliced_wasserstein(data, samples),
            "precision": precision(reference, samples)}


class MLPClassifier(nn.Module):
    def __init__(self, n_dim=2, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        return self.net(x)


def train_classifier(X, y, steps=2000):
    clf = MLPClassifier(X.shape[1], int(y.max()) + 1)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (512,))
        loss = F.cross_entropy(clf(X[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return clf.eval()


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="all", choices=["all", "samples", "steps", "guidance", "classify"])
    p.add_argument("--n_steps", type=int, default=200)
    p.add_argument("--schedule", default="linear", choices=["linear", "cosine", "sigmoid"])
    p.add_argument("--train_steps", type=int, default=15000)
    p.add_argument("--n_samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    X, y = load_moons()
    perm = torch.randperm(X.shape[0])
    tr, te = perm[:6000], perm[6000:]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    results = {}
    run = lambda name: args.experiment in ("all", name)

    sched = NoiseScheduler(args.n_steps, args.schedule)
    print(f"Training conditional DDPM (T={args.n_steps}, {args.schedule} schedule)...")
    model = train(ConditionalDDPM(n_dim=2, n_steps=args.n_steps, num_classes=2), sched, Xtr, ytr, steps=args.train_steps)
    torch.save(model.state_dict(), os.path.join(args.out, "conditional_ddpm_moons.pth"))

    if run("samples"):
        s_uncond = sample(model, args.n_samples, sched)
        s0 = sampleCFG(model, args.n_samples // 2, sched, 2.0, 0)
        s1 = sampleCFG(model, args.n_samples // 2, sched, 2.0, 1)
        Xte_ = Xte[: args.n_samples]
        results["samples"] = {
            "model": quality(Xte_, s_uncond, Xtr),
            "real_data_reference": quality(Xte_, Xtr[: args.n_samples], Xtr[args.n_samples:]),
            "gaussian_noise_reference": quality(Xte_, torch.randn(args.n_samples, 2) * 0.6, Xtr),
        }
        torch.save({"uncond": s_uncond, "class0": s0, "class1": s1}, os.path.join(args.out, "samples.pt"))
        for k, v in results["samples"].items():
            print(f"  {k:<26} " + "  ".join(f"{m} {x:.3f}" for m, x in v.items()))

    if run("guidance"):
        clf = train_classifier(Xtr, ytr)
        clf_test_acc = (clf(Xte).argmax(1) == yte).float().mean().item()
        rows = []
        for s in [0.0, 0.5, 1.0, 2.0, 4.0]:
            correct, w2 = 0, 0.0
            for c in (0, 1):
                xs = sampleCFG(model, 1000, sched, s, c)
                correct += (clf(xs).argmax(1) == c).sum().item()
                w2 += sliced_wasserstein(Xte[yte == c], xs) / 2
            rows.append({"guidance_scale": s, "accuracy": correct / 2000, "class_sliced_w2": w2})
            print(f"  guidance {s:>3}: accuracy {correct / 2000:.3f}  per-class sliced W2 {w2:.3f}")
        results["guidance"] = {"classifier_test_accuracy": clf_test_acc, "sweep": rows}

    if run("classify"):
        cd = ClassifierDDPM(model, sched)
        acc = (cd.predict(Xte) == yte).float().mean().item()
        results["classify"] = {"diffusion_classifier_test_accuracy": acc}
        print(f"Diffusion classifier test accuracy {acc:.3f}")

    if run("steps"):
        rows = []
        for T in [10, 50, 100, 150, 200]:
            # cosine schedule: every T ends in (almost) pure noise, so T is the only variable
            sch = NoiseScheduler(T, "cosine")
            m = train(DDPM(n_dim=2, n_steps=T), sch, Xtr, steps=args.train_steps // 2, log_every=0)
            q = quality(Xte[: args.n_samples], sample(m, args.n_samples, sch), Xtr)
            rows.append({"T": T, **q})
            print(f"  T={T:>3}: " + "  ".join(f"{k} {v:.3f}" for k, v in q.items()))
        results["steps"] = rows

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
