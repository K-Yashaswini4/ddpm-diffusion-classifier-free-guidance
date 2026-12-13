import torch
import torch.utils
import torch.utils.data
from tqdm.auto import tqdm
from torch import nn
import argparse
import torch.nn.functional as F
import utils
import dataset
import os
import numpy as np
import matplotlib.pyplot as plt

class NoiseScheduler():
    def __init__(self, num_timesteps=50, type="linear", **kwargs):
        self.num_timesteps = num_timesteps
        self.type = type
        if type == "linear":
            self.init_linear_schedule(**kwargs)
        else:
            raise NotImplementedError(f"{type} scheduler is not implemented")

    def init_linear_schedule(self, beta_start, beta_end):
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def __len__(self):
        return self.num_timesteps
    
class DDPM(nn.Module):
    def __init__(self, n_dim=3, n_steps=200):
        super().__init__()
        self.n_steps = n_steps
        self.model = nn.Sequential(
    nn.Linear(64, 128),  # Change n_dim to 64
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 64)  # Keep the same output size as input
)

    
    def forward(self, x, t):
        return self.model(x)
    
class ConditionalDDPM():
    def __init__(self, model, num_classes):
        self.model = model
        self.num_classes = num_classes
    
    def forward(self, x, t, labels):
        # Inject class conditioning
        label_emb = self.embed_labels(labels)
        return self.model(x, t, label_emb)
    
    def embed_labels(self, labels):
        return nn.functional.one_hot(labels, num_classes=self.num_classes).float()

class ClassifierDDPM():
    def __init__(self, model: ConditionalDDPM, noise_scheduler):
        self.model = model
        self.noise_scheduler = noise_scheduler
    
    def __call__(self, x):
        return self.predict(x)
    
    def predict(self, x):
        # Implement classification using the diffusion process
        return torch.argmax(self.predict_proba(x), dim=1)
    
    def predict_proba(self, x):
        # Compute class probabilities
        return torch.softmax(self.model.forward(x), dim=1)

def train(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    model.train()
    for epoch in range(epochs):
        for x in dataloader:
            optimizer.zero_grad()
            t = torch.randint(0, model.n_steps, (x.shape[0],))
            noise = torch.randn_like(x)
            xt = torch.sqrt(noise_scheduler.alpha_bars[t, None]) * x + torch.sqrt(1 - noise_scheduler.alpha_bars[t, None]) * noise
            loss = torch.nn.functional.mse_loss(model(xt, t), noise)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")

    # Save trained model
    torch.save(model.state_dict(), "albatross_model.pth")
    print("Model saved as albatross_model.pth")



def sample(model, noise_scheduler, prior_samples):
    model.eval()
    samples = torch.tensor(prior_samples, dtype=torch.float32)
    with torch.no_grad():
        for t in reversed(range(1, model.n_steps + 1)):
            noise_scale = noise_scheduler.betas[t-1] ** 0.5
            noise = torch.randn_like(samples) if t > 1 else torch.zeros_like(samples)
            samples = (1 / noise_scheduler.alphas[t-1]) * (samples - (noise_scheduler.betas[t-1] / (1 - noise_scheduler.alpha_bars[t-1]) ** 0.5) * model(samples, torch.full((samples.shape[0],), t-1))) + noise_scale * noise
    
    # Save generated samples
    np.save("albatross_samples.npy", samples.numpy())
    print("Samples saved as albatross_samples.npy")

    return samples

class ConditionalDDPM(nn.Module):
    def __init__(self, n_dim=3, n_steps=200, num_classes=10):
        super().__init__()
        self.n_steps = n_steps
        self.num_classes = num_classes
        self.model = nn.Sequential(
            nn.Linear(64 + num_classes, 128),  # Input dimension + label embedding
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64)  # Keep the same output size as input
        )
    
    def forward(self, x, t, labels):
        label_emb = F.one_hot(labels, num_classes=self.num_classes).float()
        x = torch.cat([x, label_emb], dim=1)  # Concatenate label embedding
        return self.model(x)

def trainConditional(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    model.train()
    for epoch in range(epochs):
        for x, labels in dataloader:
            optimizer.zero_grad()
            t = torch.randint(0, model.n_steps, (x.shape[0],))
            noise = torch.randn_like(x)
            xt = torch.sqrt(noise_scheduler.alpha_bars[t, None]) * x + torch.sqrt(1 - noise_scheduler.alpha_bars[t, None]) * noise
            loss = torch.nn.functional.mse_loss(model(xt, t, labels), noise)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")
    torch.save(model.state_dict(), "conditional_ddpm_model.pth")
    print("Model saved as conditional_ddpm_model.pth")

def sampleConditional(model, noise_scheduler, prior_samples, labels):
    model.eval()
    samples = torch.tensor(prior_samples, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)
    with torch.no_grad():
        for t in reversed(range(1, model.n_steps + 1)):
            noise_scale = noise_scheduler.betas[t-1] ** 0.5
            noise = torch.randn_like(samples) if t > 1 else torch.zeros_like(samples)
            samples = (1 / noise_scheduler.alphas[t-1]) * (samples - (noise_scheduler.betas[t-1] / (1 - noise_scheduler.alpha_bars[t-1]) ** 0.5) * model(samples, torch.full((samples.shape[0],), t-1), labels)) + noise_scale * noise
    np.save("conditional_ddpm_samples.npy", samples.numpy())
    print("Samples saved as conditional_ddpm_samples.npy")
    return samples

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample'], default='sample')
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--n_dim", type=int, default=3)
    parser.add_argument("--n_steps", type=int, default=200)
    parser.add_argument("--prior_samples", type=str, default="albatross_prior_samples.npy")
    parser.add_argument("--labels", type=str, default="albatross_labels.npy")
    parser.add_argument("--lbeta", type=float, default=0.0001)
    parser.add_argument("--ubeta", type=float, default=0.02)
    args = parser.parse_args()
    utils.seed_everything(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ConditionalDDPM(n_dim=args.n_dim, n_steps=args.n_steps, num_classes=args.num_classes).to(device)
    noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, beta_start=args.lbeta, beta_end=args.ubeta)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"Dataset path: {args.dataset}")
    
    if args.mode == "train":
        data_X, labels = dataset.load_dataset(args.dataset)
        if labels is None:
            labels = torch.zeros(data_X.shape[0], dtype=torch.long)
        dataloader = torch.utils.data.DataLoader(list(zip(data_X, labels)), batch_size=args.batch_size, shuffle=True)
        trainConditional(model, noise_scheduler, dataloader, optimizer, args.epochs, "conditional_ddpm")
    elif args.mode == "sample":
        model.load_state_dict(torch.load("conditional_ddpm_model.pth"))
        prior_samples = np.load(args.prior_samples)
        labels = np.load(args.labels)
        samples = sampleConditional(model, noise_scheduler, prior_samples, labels)
        np.save("conditional_ddpm_samples.npy", samples.numpy())

