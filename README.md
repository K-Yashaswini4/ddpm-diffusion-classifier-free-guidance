# 🌫️ Denoising Diffusion Models & Classifier-Free Guidance

PyTorch implementations of **Denoising Diffusion Probabilistic Models (DDPMs)** on low-dimensional datasets:

1. **Unconditional DDPM.** Forward noising, ε-prediction training and reverse sampling, plus a study of the number of diffusion steps **T** and of **linear / cosine / sigmoid** noise schedules, scored by negative log-likelihood (NLL).
2. **Albatross (64-D) DDPM.** Training, then **deterministic sampling** from a fixed set of prior samples so that the outputs can be reproduced exactly.
3. **Conditional DDPM + Classifier-Free Guidance (CFG).** Class labels are injected as one-hot vectors, with sampling as ε = (1 + s)·ε_cond − s·ε_uncond over a sweep of guidance scales s.
4. **Diffusion as a classifier.** A training-free **Classifier-DDPM** picks the class whose conditional denoiser gives the lowest reconstruction error, and is compared against a separately trained MLP classifier.

> Course project · CS 726 (Advanced Machine Learning), IIT Bombay · Spring 2025

---

## ⚙️ Method

**Forward process:** x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε, with ε ~ N(0, I)

**Training objective:** L = E‖ε − ε_θ(x_t, t)‖²

**Reverse step:** x_{t−1} = (1/√α_t) · (x_t − (β_t/√(1 − ᾱ_t)) · ε_θ(x_t, t)) + σ_t z

**Noise schedules:**
- *Linear:* β from β_min to β_max
- *Cosine:* ᾱ_t follows cos²
- *Sigmoid:* slow start, then a sharp rise

**Experiments:**
- T ∈ {10, 50, 100, 150, 200} with other settings fixed → NLL vs T (`nll_vs_T.png`)
- Several (β_min, β_max) pairs, plus cosine and sigmoid schedules
- CFG guidance-scale sweep, evaluated by the accuracy of a trained classifier on the generated samples

---

## 📁 Files

| File | What it does |
|---|---|
| `1.1_1&2.py` | Unconditional DDPM with linear, cosine and sigmoid schedulers; T and β sweeps |
| `sample.py` | Training and sampling driver with a loss-vs-timestep plot |
| `1.1_3.py` | 64-D Albatross DDPM: trains `albatross_model.pth` and samples deterministically from `albatross_prior_samples.npy` |
| `reproduce.py` | Regenerates the Albatross samples from the saved model and compares them with a PCA plot. It imports `DDPM` and `NoiseScheduler` from a module named `samri`; those are the same classes as in `1.1_3.py` |
| `1.2_1.py` | Conditional DDPM with one-hot label conditioning |
| `1.2_2.py` | Classifier-free guidance sampling, MLP classifier training, and accuracy of generated samples on two-moons |
| `clsss.py` | CFG sampling plus the training-free `ClassifierDDPM` |
| `samridh.py` | Combined conditional DDPM, CFG and classifier pipeline on two-moons |
| `1.2_3.py` | Extended DDPM template with all three schedulers and `sampleCFG` / `sampleSVDD` interfaces |
| `labels.py` | Generates class labels for the Albatross prior samples |
| `dataset.py` | Dataset loaders: moons, circles, many-circles, blobs, helix, Albatross |
| `utils.py` | Evaluation metrics: kernel-density NLL and Earth Mover's Distance |

## 🚀 Running

```bash
pip install -r requirements.txt torch
python "1.1_1&2.py" --mode train --dataset moons --n_dim 2 --n_steps 200
python 1.1_3.py --mode sample --prior_samples albatross_prior_samples.npy
python 1.2_2.py --mode train --dataset moons     # conditional DDPM on two-moons
python 1.2_2.py --mode sample --dataset moons    # CFG sampling
```

The trained checkpoints (`*.pth`) and `.npy` data files are produced by the scripts above.

---

## ✅ Corrected implementation: `ddpm.py`

`ddpm.py` is a clean, tested rewrite of the course scripts in one file:

- **Timestep conditioning:** a sinusoidal embedding of t is fed to the denoiser.
- **Correct reverse step:** x_{t−1} = (x_t − β_t/√(1−ᾱ_t)·ε_θ)/√α_t + σ_t z, using the DDPM posterior variance.
- **Proper classifier-free guidance:** a dedicated *null* label (dropped in for 20% of training samples) plays the unconditional model, instead of reusing a real class.
- **Training-free `ClassifierDDPM`:** picks the class whose conditional denoiser best predicts the added noise, averaged over random timesteps.
- **Schedules:** linear, cosine and sigmoid.

```bash
pip install torch scikit-learn numpy matplotlib
python ddpm.py --experiment all      # trains on two-moons, writes results/metrics.json
```

### Results on two-moons (CPU, ~5 min)

![results](results/ddpm_results.png)

| Samples | Course NLL ↓ | Sliced W2 ↓ | On-manifold ↑ |
|---|---|---|---|
| **DDPM (T = 200)** | 0.935 | **0.023** | 89% |
| Held-out real data | 0.946 | 0.023 | 100% |
| Gaussian noise | 1.087 | 0.183 | 31% |

- **Diffusion steps (cosine schedule):** quality improves sharply from T = 10 (W2 0.077, 70% on-manifold) to T ≥ 100 (W2 ≈ 0.026, ≈89%), then levels off.
- **Guidance:** class-conditional samples are classified correctly 100% of the time even at s = 0, because the moons are easy to separate. Raising s moves samples away from the true class distribution (per-class W2 rises from 0.030 at s = 0 to 0.243 at s = 4): guidance trades diversity for class adherence.
- **Diffusion as a classifier:** 99.1% test accuracy, with no classifier trained.

The course NLL uses a very wide kernel, so it barely separates good samples from noise. Sliced W2 and the on-manifold share are the more informative measures here.

The numbered scripts (`1.1_*.py`, `1.2_*.py`, …) are the original course submission and are kept for reference.

## 🧰 Tech

`Python` · `PyTorch` · `NumPy` · `scikit-learn` · `Matplotlib`
