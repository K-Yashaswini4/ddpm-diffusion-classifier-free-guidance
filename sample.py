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

class NoiseScheduler():
    """
    Noise scheduler for the DDPM model

    Args:
        num_timesteps: int, the number of timesteps
        type: str, the type of scheduler to use
        beta_start: float, the starting beta value (noise level)
        beta_end: float, the ending beta value (noise level)
    """
    def __init__(self, num_timesteps=50, type="linear", beta_start=1e-4, beta_end=0.02):
        self.num_timesteps = num_timesteps
        self.type = type
        
        if type == "linear":
            self.init_linear_schedule(beta_start, beta_end)
        elif type == "cosine":
            self.init_cosine_schedule(beta_start, beta_end)
        else:
            raise NotImplementedError(f"Scheduler type {type} not implemented.")
    
    def init_linear_schedule(self, beta_start, beta_end):
        """
        Initialize a linear beta schedule.
        The betas will increase linearly from `beta_start` to `beta_end` across the timesteps.
        """
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)  # Cumulative product of alphas
    
    def init_cosine_schedule(self, beta_start, beta_end):
        """
        Initialize a cosine schedule for betas.
        """
        timesteps = torch.arange(self.num_timesteps)
        scale = (torch.cos((timesteps / self.num_timesteps + 0.008) * torch.pi / 2) + 1) / 2
        self.betas = beta_start + (beta_end - beta_start) * scale
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
    
    def __len__(self):
        return self.num_timesteps


class DDPM(nn.Module):
    def __init__(self, n_dim=3, n_steps=200):
        """
        Noise prediction network for the DDPM
        
        Args:
            n_dim: int, the dimensionality of the data
            n_steps: int, the number of steps in the diffusion process
        """
        super().__init__()
        self.n_dim = n_dim
        self.n_steps = n_steps
        
        # Define a simple neural network for predicting the noise at timestep t
        self.time_embed = nn.Sequential(
            nn.Linear(n_steps, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_dim)
        )
        
        # The model that will predict the noise
        self.model = nn.Sequential(
            nn.Linear(n_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_dim)
        )
        
    def forward(self, x, t):
        """
        Args:
            x: torch.Tensor, the input data tensor [batch_size, n_dim]
            t: torch.Tensor, the timestep tensor [batch_size]
            
        Returns:
            torch.Tensor, the predicted noise tensor [batch_size, n_dim]
        """
        # Embed the timestep into a vector (time embedding)
        t_emb = self.time_embed(t)
        
        # The noise prediction model
        predicted_noise = self.model(x + t_emb)
        return predicted_noise

@torch.no_grad()
def sample(model, n_samples, noise_scheduler, return_intermediate=False): 
    """
    Sample from the model
    
    Args:
        model: DDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        return_intermediate: bool
    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]
    
    If `return_intermediate` is `False`,
        returns: torch.Tensor, samples from the model [n_samples, n_dim]
    Else
        returns: a list of intermediate steps
    """   
    # Start with random noise
    x_t = torch.randn(n_samples, model.n_dim).to(device)
    intermediates = []
    
    # Reverse the diffusion process
    for t in tqdm(reversed(range(noise_scheduler.num_timesteps)), desc="Sampling"):
        # Predict the noise at timestep t
        predicted_noise = model(x_t, torch.tensor([t]*n_samples).to(device))
        
        # Compute the mean and variance for the reverse process
        alpha_t = noise_scheduler.alpha_bar[t]
        beta_t = noise_scheduler.betas[t]
        mean = (x_t - beta_t * predicted_noise) / torch.sqrt(alpha_t)
        noise = torch.randn_like(x_t)  # sample from normal distribution
        
        if t > 0:
            # Add noise based on variance
            x_t = mean + torch.sqrt(1.0 - alpha_t) * noise
        else:
            # No noise at the final step
            x_t = mean

        if return_intermediate:
            intermediates.append(x_t)

    if return_intermediate:
        return intermediates
    else:
        return x_t

def train(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    """
    Train the model and save the model and necessary plots

    Args:
        model: DDPM, model to train
        noise_scheduler: NoiseScheduler, scheduler for the noise
        dataloader: torch.utils.data.DataLoader, dataloader for the dataset
        optimizer: torch.optim.Optimizer, optimizer to use
        epochs: int, number of epochs to train the model
        run_name: str, path to save the model
    """
    model.train()
    for epoch in range(epochs):
        for i, (data, _) in enumerate(dataloader):
            data = data.to(device)
            
            # Sample a random timestep from the noise scheduler
            t = torch.randint(0, noise_scheduler.num_timesteps, (data.size(0),), device=device)
            
            # Forward diffusion process (adding noise)
            noise = torch.randn_like(data)
            noisy_data = data * torch.sqrt(noise_scheduler.alpha_bar[t]) + noise * torch.sqrt(1 - noise_scheduler.alpha_bar[t])
            
            # Forward pass: Predict the noise at timestep t
            predicted_noise = model(noisy_data, t)
            
            # Compute the loss (mean squared error between predicted and actual noise)
            loss = F.mse_loss(predicted_noise, noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Save model and loss every epoch
            if i % 100 == 0:
                print(f'Epoch {epoch}/{epochs}, Step {i}/{len(dataloader)}, Loss: {loss.item()}')

        # Save the model periodically
        torch.save(model.state_dict(), f'{run_name}/model.pth')

def plot_loss_vs_t():
    # Implement the plot to study the effect of different T values on loss or sample quality
    pass


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample'], default='sample')
    parser.add_argument("--n_steps", type=int, default=None)  # This is no longer used in the loop.
    parser.add_argument("--lbeta", type=float, default=None)
    parser.add_argument("--ubeta", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_dim", type=int, default=None)

    args = parser.parse_args()

    utils.seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Values of T for experimentation
    T_values = [10, 50, 100, 150, 200]

    for T in T_values:
        # Update run_name to reflect the current T value
        run_name = f'exps/ddpm_{args.n_dim}_{T}_{args.lbeta}_{args.ubeta}_{args.dataset}'  # Include T in the name
        os.makedirs(run_name, exist_ok=True)

        # Initialize model and noise scheduler for each T value
        model = DDPM(n_dim=args.n_dim, n_steps=T).to(device)
        noise_scheduler = NoiseScheduler(num_timesteps=T, beta_start=args.lbeta, beta_end=args.ubeta)
        
        if args.mode == 'train':
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            data_X, data_y = dataset.load_dataset(args.dataset)
            data_X = data_X.to(device)
            data_y = data_y.to(device)
            dataloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data_X, data_y), batch_size=args.batch_size, shuffle=True)

            # Train the model with the current T value
            print(f"Training model for T = {T}...")
            train(model, noise_scheduler, dataloader, optimizer, args.epochs, run_name)
            print(f"Training completed for T = {T}!")

        elif args.mode == 'sample':
            model.load_state_dict(torch.load(f'{run_name}/model.pth'))
            samples = sample(model, args.n_samples, noise_scheduler)
            torch.save(samples, f'{run_name}/samples_{args.seed}_{args.n_samples}.pth')

        else:
            raise ValueError(f"Invalid mode {args.mode}")
