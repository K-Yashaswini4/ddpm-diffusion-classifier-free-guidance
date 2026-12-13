import torch
import numpy as np
from samri import DDPM, NoiseScheduler  # Import necessary classes
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Define parameters
n_dim = 64  # Change if required
n_steps = 200
prior_samples_path = "data/albatross_prior_samples.npy"

# Load trained model
model = DDPM(n_dim=n_dim, n_steps=n_steps)
model.load_state_dict(torch.load("albatross_model.pth"))
model.eval()

# Load Noise Scheduler
noise_scheduler = NoiseScheduler(num_timesteps=n_steps, beta_start=0.0001, beta_end=0.02)

# Load prior samples
prior_samples = np.load(prior_samples_path)
prior_samples = torch.tensor(prior_samples, dtype=torch.float32)

# Generate samples
def sample(model, noise_scheduler, prior_samples):
    model.eval()
    samples = prior_samples.clone()
    with torch.no_grad():
        for t in reversed(range(1, model.n_steps + 1)):
            noise_scale = noise_scheduler.betas[t-1] ** 0.5
            noise = torch.randn_like(samples) if t > 1 else torch.zeros_like(samples)
            samples = (1 / noise_scheduler.alphas[t-1]) * (samples - (noise_scheduler.betas[t-1] / (1 - noise_scheduler.alpha_bars[t-1]) ** 0.5) * model(samples, torch.full((samples.shape[0],), t-1))) + noise_scale * noise
    
    return samples

# Generate and save new samples
reproduced_samples = sample(model, noise_scheduler, prior_samples)
np.save("albatross_samples_reproduce.npy", reproduced_samples.numpy())

print("Reproduced samples saved as albatross_samples_reproduce.npy")

# Load original samples for comparison
original_samples = np.load("albatross_prior_samples.npy")

# Compute reproduction error (L2 norm)
error = np.linalg.norm(original_samples - reproduced_samples.numpy())

print(f"Reproduction Error: {error}")

# Reduce dimensions to 2D using PCA
pca = PCA(n_components=2)
original_2d = pca.fit_transform(original_samples)
reproduced_2d = pca.transform(reproduced_samples)  # Use same PCA model for consistency

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(original_2d[:, 0], original_2d[:, 1], color='blue', alpha=0.5, label='Original')
plt.scatter(reproduced_2d[:, 0], reproduced_2d[:, 1], color='red', alpha=0.5, label='Reproduced')
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("Original vs Reproduced Samples (PCA Projection)")
plt.legend()
plt.show()

