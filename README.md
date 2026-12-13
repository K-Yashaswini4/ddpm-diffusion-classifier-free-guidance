# Denoising Diffusion Models and Classifier-Free Guidance

PyTorch implementations of denoising diffusion probabilistic models (DDPMs) on low-dimensional data. The repository covers:

1. an unconditional DDPM, with experiments on the number of diffusion steps $T$ and on linear, cosine and sigmoid noise schedules;
2. a DDPM on the 64-dimensional Albatross data, with deterministic sampling from fixed prior samples so that outputs can be reproduced exactly;
3. a class-conditional DDPM with classifier-free guidance;
4. using the conditional model as a classifier without training a separate network.

Course project, CS 726 (Advanced Machine Learning), IIT Bombay, Spring 2025.

## Method

The forward process adds Gaussian noise according to a variance schedule $\beta_t$:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).$$

A network $\epsilon_\theta(x_t, t)$ is trained to predict the noise by minimizing $\mathbb{E}\lVert \epsilon - \epsilon_\theta(x_t, t)\rVert^2$. Sampling runs the reverse process

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\,\epsilon_\theta(x_t, t)\right) + \sigma_t z.$$

For classifier-free guidance, the same network is trained with and without the class label. Sampling then uses $\hat\epsilon = (1 + s)\,\epsilon_\theta(x_t, t, y) - s\,\epsilon_\theta(x_t, t, \varnothing)$, where $s$ is the guidance scale.

## Reference implementation: `ddpm.py`

`ddpm.py` is a single-file, tested rewrite of the course code. Compared with the original scripts, it:

- conditions the denoiser on $t$ through a sinusoidal embedding;
- uses the reverse step above with the DDPM posterior variance;
- trains the unconditional model with a separate null label (used for 20% of training samples), so that no real class has to stand in for it;
- implements `ClassifierDDPM`, which chooses the class whose conditional denoiser best predicts the added noise, averaged over random timesteps;
- supports linear, cosine and sigmoid schedules.

```bash
pip install torch scikit-learn numpy matplotlib
python ddpm.py --experiment all    # trains on two-moons and writes results/metrics.json
```

### Results on two-moons

The full run takes about five minutes on a CPU.

![Samples and metrics](results/ddpm_results.png)

| Samples | Course NLL (lower is better) | Sliced W2 (lower is better) | On-manifold (higher is better) |
|---|---|---|---|
| DDPM, T = 200 | 0.935 | 0.023 | 89% |
| Held-out real data | 0.946 | 0.023 | 100% |
| Gaussian noise | 1.087 | 0.183 | 31% |

- **Number of steps (cosine schedule).** Quality improves sharply from $T = 10$ (sliced W2 0.077, 70% on-manifold) to $T \geq 100$ (W2 about 0.026, about 89%), and changes little beyond that.
- **Guidance scale.** Conditional samples are assigned to the correct class 100% of the time even at $s = 0$, because the two moons are easy to separate. Increasing $s$ pushes samples away from the true class distribution: per-class W2 rises from 0.030 at $s = 0$ to 0.243 at $s = 4$. Guidance trades sample diversity for class adherence.
- **Diffusion model as a classifier.** 99.1% test accuracy without a separately trained classifier.

The course NLL metric uses a very wide kernel and barely separates good samples from noise. Sliced Wasserstein distance and the on-manifold fraction are more informative for this data.

## Original course scripts

The numbered scripts are the original course submission and are kept for reference.

| File | Description |
|---|---|
| `1.1_1&2.py` | Unconditional DDPM with linear, cosine and sigmoid schedules; sweeps over $T$ and $\beta$ |
| `sample.py` | Training and sampling driver with a loss-against-timestep plot |
| `1.1_3.py` | Albatross DDPM: trains `albatross_model.pth` and samples deterministically from `albatross_prior_samples.npy` |
| `reproduce.py` | Regenerates the Albatross samples from the saved model and compares them with PCA. It imports `DDPM` and `NoiseScheduler` from a module named `samri`, which contains the same classes as `1.1_3.py` |
| `1.2_1.py` | Conditional DDPM with one-hot labels |
| `1.2_2.py` | Classifier-free guidance, an MLP classifier, and classification accuracy of generated samples |
| `clsss.py` | Guided sampling and a training-free `ClassifierDDPM` |
| `samridh.py` | Combined conditional DDPM, guidance and classifier pipeline on two-moons |
| `1.2_3.py` | Extended template with all three schedules and `sampleCFG` / `sampleSVDD` interfaces |
| `labels.py` | Class labels for the Albatross prior samples |
| `dataset.py` | Loaders for moons, circles, many-circles, blobs, helix and Albatross |
| `utils.py` | Kernel-density NLL and Earth Mover's Distance |

```bash
pip install -r requirements.txt torch
python "1.1_1&2.py" --mode train --dataset moons --n_dim 2 --n_steps 200
python 1.1_3.py --mode sample --prior_samples albatross_prior_samples.npy
python 1.2_2.py --mode train --dataset moons
python 1.2_2.py --mode sample --dataset moons
```

Model checkpoints (`*.pth`) and `.npy` data files are created by these scripts and are not stored in the repository.
