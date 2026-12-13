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
import matplotlib.pyplot as plt
import numpy as np

class NoiseScheduler():
    def __init__(self, num_timesteps=50, type="linear", **kwargs):
        self.num_timesteps = num_timesteps
        self.type = type
        if type == "linear":
            self.init_linear_schedule(**kwargs)
        elif type == "cosine":
            self.init_cosine_schedule()
        elif type == "sigmoid":
            self.init_sigmoid_schedule(**kwargs)
        else:
            raise NotImplementedError(f"{type} scheduler is not implemented")

    def init_linear_schedule(self, beta_start, beta_end):
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32)

    def init_cosine_schedule(self):
        # Use cosine noise schedule (Nichol & Dhariwal 2021)
        s = 0.008  # Small offset for numerical stability
        timesteps = np.linspace(0, self.num_timesteps, self.num_timesteps + 1)
        alphas_cumprod = np.cos(((timesteps / self.num_timesteps) + s) / (1 + s) * (np.pi / 2)) ** 2
        self.betas = torch.tensor(1 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), dtype=torch.float32)

    def init_sigmoid_schedule(self, beta_min=0.0001, beta_max=0.02, k=10):
        # Sigmoid-shaped beta schedule (slow increase at first, rapid increase later)
        t = np.linspace(-6, 6, self.num_timesteps)
        sigmoid = 1 / (1 + np.exp(-k * t))
        self.betas = torch.tensor(beta_min + (beta_max - beta_min) * sigmoid, dtype=torch.float32)

    def __len__(self):
        return self.num_timesteps
    
class DDPM(nn.Module):
    def __init__(self, n_dim=3, n_steps=200):
        super().__init__()
        self.n_steps = n_steps
        self.model = nn.Sequential(
            nn.Linear(n_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_dim)
        )
    
    def forward(self, x, t):
        return self.model(x)

def train(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    model.train()
    for epoch in range(epochs):
        for x, _ in dataloader:
            optimizer.zero_grad()
            t = torch.randint(0, model.n_steps, (x.shape[0],), device=x.device)  # Sample random timesteps
            target = x  # Assume target is the original data (denoising objective)
            loss = torch.nn.functional.mse_loss(model(x, t), target)  # Compute loss
            loss.backward()
            optimizer.step()


def sample(model, n_samples, noise_scheduler):
    model.eval()
    with torch.no_grad():
        samples = torch.randn(n_samples, model.model[0].in_features)
        for t in reversed(range(model.n_steps)):
            samples = model(samples, torch.full((n_samples,), t))
    return samples



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample'], default='sample')
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_dim", type=int, default=3)
    parser.add_argument("--n_steps", type=int, default=200, help="Number of diffusion steps")
    parser.add_argument("--lbeta", type=float, default=0.0005, help="Lower bound of beta")
    parser.add_argument("--ubeta", type=float, default=0.01, help="Upper bound of beta")


    args = parser.parse_args()
    utils.seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    Ts = [10, 50, 100, 150, 200]
    NLLs = []
    for T in Ts:
        model = DDPM(n_dim=args.n_dim, n_steps=T)
        model = model.to(device)

        noise_scheduler = NoiseScheduler(num_timesteps=T, type="linear", beta_start=0.0001, beta_end=0.02)
        #noise_scheduler = NoiseScheduler(num_timesteps=T, type="cosine")
        #noise_scheduler = NoiseScheduler(num_timesteps=T, type="sigmoid", beta_min=0.0001, beta_max=0.02, k=10)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        data_X, data_Y = dataset.load_dataset(args.dataset)
        dataloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data_X, data_Y), batch_size=args.batch_size, shuffle=True)

        train(model, noise_scheduler, dataloader, optimizer, args.epochs, f'ddpm_{T}')
        samples = sample(model, args.n_samples, noise_scheduler)
        nll = utils.get_nll(data_X, samples)
        NLLs.append(nll.item())
    
    plt.plot(Ts, NLLs, marker='o')
    plt.xlabel("Number of Diffusion Steps (T)")
    plt.ylabel("Negative Log Likelihood (NLL)")
    plt.title("Effect of T on Sample Quality")
    plt.savefig("nll_vs_T.png")
    plt.show()
