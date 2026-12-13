import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
from tqdm.auto import tqdm
import argparse
import numpy as np
import matplotlib.pyplot as plt
import utils
import dataset
import os

# Noise Scheduler
class NoiseScheduler():
    def __init__(self, num_timesteps=50, type="linear", beta_start=0.0001, beta_end=0.02, **kwargs):
        self.num_timesteps = num_timesteps
        self.type = type

        if type == "linear":
            self.init_linear_schedule(beta_start, beta_end)
        else:
            raise NotImplementedError(f"{type} scheduler is not implemented")

    def init_linear_schedule(self, beta_start, beta_end):
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def __len__(self):
        return self.num_timesteps

# Conditional DDPM Model
class ConditionalDDPM(nn.Module):
    def __init__(self, n_dim=64, n_steps=200, num_classes=10):
        super().__init__()
        self.n_steps = n_steps
        self.num_classes = num_classes
        self.model = nn.Sequential(
            nn.Linear(n_dim + num_classes, 128),  # Input dimension + label embedding
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_dim)  # Output dimension matches input
        )
    
    def forward(self, x, t, labels):
        # Convert labels to one-hot encoding
        label_emb = F.one_hot(labels, num_classes=self.num_classes).float()
        # Concatenate label embedding with input
        x = torch.cat([x, label_emb], dim=1)
        return self.model(x)

# Training Function for Conditional DDPM
def trainConditional(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    model.train()
    for epoch in range(epochs):
        for x, labels in dataloader:
            optimizer.zero_grad()
            t = torch.randint(0, model.n_steps, (x.shape[0],))
            noise = torch.randn_like(x)
            xt = torch.sqrt(noise_scheduler.alpha_bars[t, None]) * x + torch.sqrt(1 - noise_scheduler.alpha_bars[t, None]) * noise
            loss = F.mse_loss(model(xt, t, labels), noise)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")
    torch.save(model.state_dict(), f"{run_name}/conditional_ddpm_model.pth")
    print(f"Model saved as {run_name}/conditional_ddpm_model.pth")

# Sampling Function for Conditional DDPM with Guidance
def sampleConditional(model, noise_scheduler, prior_samples, labels, guidance_scale=1.0):
    model.eval()
    samples = torch.tensor(prior_samples, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)
    with torch.no_grad():
        for t in reversed(range(1, model.n_steps + 1)):
            noise_scale = noise_scheduler.betas[t-1] ** 0.5
            noise = torch.randn_like(samples) if t > 1 else torch.zeros_like(samples)
            # Predict noise with and without labels
            noise_pred = model(samples, torch.full((samples.shape[0],), t-1), labels)
            noise_pred_uncond = model(samples, torch.full((samples.shape[0],), t-1), torch.zeros_like(labels))
            # Apply guidance
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred - noise_pred_uncond)
            # Update samples
            samples = (1 / noise_scheduler.alphas[t-1]) * (samples - (noise_scheduler.betas[t-1] / (1 - noise_scheduler.alpha_bars[t-1]) ** 0.5) * noise_pred) + noise_scale * noise
    np.save(f"{run_name}/conditional_ddpm_samples.npy", samples.numpy())
    print(f"Samples saved as {run_name}/conditional_ddpm_samples.npy")
    return samples

# ClassifierDDPM for Training-Free Classification
class ClassifierDDPM():
    def __init__(self, model: ConditionalDDPM, noise_scheduler):
        self.model = model
        self.noise_scheduler = noise_scheduler
    
    def predict(self, x):
        return torch.argmax(self.predict_proba(x), dim=1)
    
    def predict_proba(self, x):
        # Compute likelihood for each class
        probs = []
        for label in range(self.model.num_classes):
            labels = torch.full((x.shape[0],), label, dtype=torch.long)
            noise_pred = self.model(x, torch.zeros(x.shape[0], dtype=torch.long), labels)
            probs.append(-F.mse_loss(x, noise_pred, reduction='none').mean(dim=1))
        return torch.softmax(torch.stack(probs, dim=1), dim=1)

# Main Function
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample'], default='sample')
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dataset", type=str, default="albatross")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--n_dim", type=int, default=64)  # Updated to match Albatross dataset
    parser.add_argument("--n_steps", type=int, default=200)
    parser.add_argument("--prior_samples", type=str, default="data/albatross_prior_samples.npy")
    parser.add_argument("--labels", type=str, default="data/albatross_labels.npy")
    parser.add_argument("--lbeta", type=float, default=0.0001)
    parser.add_argument("--ubeta", type=float, default=0.02)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    args = parser.parse_args()
    utils.seed_everything(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run_name = f"exps/ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}"
    os.makedirs(run_name, exist_ok=True)

    # Initialize model and noise scheduler
    model = ConditionalDDPM(n_dim=args.n_dim, n_steps=args.n_steps, num_classes=args.num_classes).to(device)
    noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, beta_start=args.lbeta, beta_end=args.ubeta)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.mode == "train":
        # Load dataset
        data_X, labels = dataset.load_dataset(args.dataset)
        if labels is None:
            labels = torch.zeros(data_X.shape[0], dtype=torch.long)
        dataloader = torch.utils.data.DataLoader(list(zip(data_X, labels)), batch_size=args.batch_size, shuffle=True)
        trainConditional(model, noise_scheduler, dataloader, optimizer, args.epochs, run_name)
    elif args.mode == "sample":
        # Load trained model
        model.load_state_dict(torch.load(f"{run_name}/conditional_ddpm_model.pth"))
        prior_samples = np.load(args.prior_samples)
        labels = np.load(args.labels)
        # Generate samples with guidance
        samples = sampleConditional(model, noise_scheduler, prior_samples, labels, guidance_scale=args.guidance_scale)
        # Save generated samples
        np.save(f"{run_name}/conditional_ddpm_samples.npy", samples.numpy())