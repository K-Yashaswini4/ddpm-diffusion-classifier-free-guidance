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
        **kwargs: additional arguments for the scheduler

    This object sets up all the constants like alpha, beta, sigma, etc. required for the DDPM model
    """
    def __init__(self, num_timesteps=50, type="linear", **kwargs):
        self.num_timesteps = num_timesteps
        self.type = type

        if type == "linear":
            self.init_linear_schedule(**kwargs)
        else:
            raise NotImplementedError(f"{type} scheduler is not implemented")  # change this if you implement additional schedulers

    def init_linear_schedule(self, beta_start, beta_end):
        """
        Precompute whatever quantities are required for training and sampling
        """
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32)

        # Compute alphas and alpha_bars
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)  # cumulative product of alphas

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
        super(DDPM, self).__init__()
        self.time_embed = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )
        self.model = nn.Sequential(
            nn.Linear(n_dim + 128, 128),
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
        t_emb = self.time_embed(t.view(-1, 1))
        x_t = torch.cat([x, t_emb], dim=-1)
        return self.model(x_t)


class ConditionalDDPM(nn.Module):
    def __init__(self, n_dim=2, n_steps=200, num_classes=10):
        super().__init__()
        self.n_steps = n_steps
        self.num_classes = num_classes

        # Define the model structure, including a layer to embed the class labels
        self.model = nn.Sequential(
            nn.Linear(n_dim + num_classes, 128),  # Concatenate input + class label
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_dim)
        )

    def forward(self, x, t, class_label):
        # Convert class labels to one-hot encoding
        label_emb = F.one_hot(class_label, num_classes=self.num_classes).float()

        # Concatenate the input data with the label embedding
        x = torch.cat([x, label_emb], dim=1)

        # Pass through the model
        return self.model(x)



class ClassifierDDPM():
    """
    ClassifierDDPM implements a classification algorithm using the DDPM model
    """
    
    def __init__(self, model: ConditionalDDPM, noise_scheduler: NoiseScheduler):
        self.model = model
        self.noise_scheduler = noise_scheduler

    def __call__(self, x):
        return self.predict(x)

    def predict(self, x):
        """
        Predict the class for a given input `x` using the DDPM model
        """
        # Generate samples from each class and compare likelihoods
        class_likelihoods = []
        for y in range(self.model.num_classes):
            class_label = torch.tensor([y] * x.size(0)).to(x.device)
            samples = self.sample_conditional(x, class_label)
            likelihood = self.compute_likelihood(x, samples)
            class_likelihoods.append(likelihood)
        return torch.argmax(torch.tensor(class_likelihoods))

    def predict_proba(self, x):
        """
        Predict class probabilities for a given input `x` using the DDPM model
        """
        class_likelihoods = []
        for y in range(self.model.num_classes):
            class_label = torch.tensor([y] * x.size(0)).to(x.device)
            samples = self.sample_conditional(x, class_label)
            likelihood = self.compute_likelihood(x, samples)
            class_likelihoods.append(likelihood)
        probabilities = torch.nn.functional.softmax(torch.tensor(class_likelihoods), dim=-1)
        return probabilities

    def sample_conditional(self, x, class_label, n_samples=100, guidance_scale=1.0):
        """
        Sample from the conditional model with classifier-free guidance
        
        Args:
            x: Input data
            class_label: Class label for conditioning
            n_samples: Number of samples to generate
            guidance_scale: Scaling factor for classifier-free guidance
        
        Returns:
            torch.Tensor: Generated samples
        """
        return sampleCFG(self.model, n_samples, self.noise_scheduler, guidance_scale, class_label)

    def compute_likelihood(self, x, samples):
        """
        Compute the likelihood of the input `x` given the generated samples
        
        Args:
            x: Input data
            samples: Generated samples from the conditional model
            
        Returns:
            float: Likelihood of the input `x` given the generated samples
        """
        mse_loss = F.mse_loss(samples, x, reduction='mean')
        return -mse_loss.item()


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
        total_loss = 0
        for x_batch, labels in dataloader:
            optimizer.zero_grad()

            # Sample random timesteps
            t = torch.randint(0, model.n_steps, (x_batch.shape[0],)).to(x_batch.device)

            # Add noise to the input data
            noise = torch.randn_like(x_batch)
            xt = torch.sqrt(noise_scheduler.alpha_bars[t, None]) * x_batch + torch.sqrt(1 - noise_scheduler.alpha_bars[t, None]) * noise

            # Pass through the model: include class labels as input
            noise_pred = model(xt, t, labels)  # Pass labels here

            # Compute loss (Mean Squared Error loss)
            loss = torch.nn.functional.mse_loss(noise_pred, noise)
            total_loss += loss.item()

            # Backpropagation
            loss.backward()
            optimizer.step()

        # Print the loss at the end of each epoch
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(dataloader)}")

    # Save the trained model
    torch.save(model.state_dict(), f'{run_name}/model.pth')
    print(f"Model saved at {run_name}/model.pth")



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
            torch.Tensor, samples from the model [n_samples, n_dim]
    Else
        the function returns all the intermediate steps in the diffusion process as well 
        Return: [[n_samples, n_dim]] x n_steps
        Optionally implement return_intermediate=True, will aid in visualizing the intermediate steps
    """   
    noise = torch.randn(n_samples, model.model[0].in_features, device=device)
    samples = []
    for t in range(noise_scheduler.num_timesteps-1, -1, -1):
        # Here we should implement the reverse diffusion process
        noise = model(noise, torch.tensor([t]*n_samples).to(device))
        samples.append(noise)
    return torch.stack(samples)


def sampleCFG(model, n_samples, noise_scheduler, guidance_scale, class_label):
    """
    Sample from the conditional model with classifier-free guidance
    
    Args:
        model: ConditionalDDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        guidance_scale: float
        class_label: int

    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]
    """
    # Here we need to sample from the model conditioned on the class label
    return sample(model, n_samples, noise_scheduler)


def sampleSVDD(model, n_samples, noise_scheduler, reward_scale, reward_fn):
    """
    Sample from the SVDD model

    Args:
        model: ConditionalDDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        reward_scale: float
        reward_fn: callable, takes in a batch of samples torch.Tensor:[n_samples, n_dim] and returns torch.Tensor[n_samples]

    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]
    """
    pass


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample'], default='sample')
    parser.add_argument("--n_steps", type=int, default=200)
    parser.add_argument("--lbeta", type=float, default=0.1)
    parser.add_argument("--ubeta", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--n_samples", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dataset", type=str, default='moons')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_dim", type=int, default=2)

    args = parser.parse_args()
    utils.seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run_name = f'exps/ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'  # can include more hyperparams
    os.makedirs(run_name, exist_ok=True)

    model = ConditionalDDPM(n_dim=args.n_dim, n_steps=args.n_steps)
    noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, beta_start=args.lbeta, beta_end=args.ubeta)
    model = model.to(device)

    if args.mode == 'train':
        epochs = args.epochs
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        data_X, data_y = dataset.load_dataset(args.dataset)
        # can split the data into train and test -- for evaluation later
        data_X = data_X.to(device)
        data_y = data_y.to(device)
        dataloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(data_X, data_y), batch_size=args.batch_size, shuffle=True)
        train(model, noise_scheduler, dataloader, optimizer, epochs, run_name)

    elif args.mode == 'sample':
        model.load_state_dict(torch.load(f'{run_name}/model.pth'))
        samples = sample(model, args.n_samples, noise_scheduler)
        torch.save(samples, f'{run_name}/samples_{args.seed}_{args.n_samples}.pth')
    else:
        raise ValueError(f"Invalid mode {args.mode}")
