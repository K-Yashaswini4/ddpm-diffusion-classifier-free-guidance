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
from sklearn.datasets import make_moons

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


class ConditionalDDPM(nn.Module):
    def __init__(self, n_dim=2, n_steps=200, num_classes=10):
        super().__init__()
        self.n_steps = n_steps
        self.num_classes = num_classes
        self.model = nn.Sequential(
            nn.Linear(n_dim + num_classes, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_dim)
        )

    def forward(self, x, t, labels):
        label_emb = F.one_hot(labels, num_classes=self.num_classes).float()
        x = torch.cat([x, label_emb], dim=1)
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
    torch.save(model.state_dict(), f"{run_name}_model.pth")
    print(f"Model saved as {run_name}_model.pth")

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

def sampleCFG(model, noise_scheduler, prior_samples, labels, guidance_scale):
    model.eval()
    samples = torch.tensor(prior_samples, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)

    with torch.no_grad():
        for t in reversed(range(1, model.n_steps + 1)):
            noise_scale = noise_scheduler.betas[t-1] ** 0.5
            noise = torch.randn_like(samples) if t > 1 else torch.zeros_like(samples)
            model_output_cond = model(samples, torch.full((samples.shape[0],), t-1), labels)
            model_output_uncond = model(samples, torch.full((samples.shape[0],), t-1), torch.zeros_like(labels))
            model_output_guided = (1 + guidance_scale) * model_output_cond - guidance_scale * model_output_uncond

            samples = (1 / noise_scheduler.alphas[t-1]) * (
                samples - (noise_scheduler.betas[t-1] / (1 - noise_scheduler.alpha_bars[t-1]) ** 0.5) * model_output_guided
            ) + noise_scale * noise

    np.save(f"guided_samples_scale_{guidance_scale}.npy", samples.numpy())
    print(f"Samples saved with guidance scale {guidance_scale}")
    return samples


class SimpleClassifier(nn.Module):
    def __init__(self, input_dim=2, num_classes=2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.fc(x)


def train_classifier(classifier, train_loader, epochs=10, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)
    classifier.train()

    for epoch in range(epochs):
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            output = classifier(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss / len(train_loader)}")

    return classifier


def evaluate_classifier(classifier, model, noise_scheduler, labels, n_dim=2, n_steps=200):
    classifier.eval()
    model.eval()

    # Generate prior samples
    prior_samples = generate_prior_samples(num_samples=len(labels), n_dim=n_dim)
    samples = torch.tensor(prior_samples, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)

    guidance_scales = [0.0, 0.5, 1.0, 2.0, 5.0]
    accuracies = []

    # Loop through different guidance scales
    for scale in guidance_scales:
        print(f"Evaluating with guidance scale: {scale}")
        # Sample with guidance
        sampled_data = sampleCFG(model, noise_scheduler, prior_samples, labels, scale)
        
        # Ensure the samples are in the correct shape for the classifier (e.g., shape [batch_size, n_dim])
        sampled_data = torch.tensor(sampled_data, dtype=torch.float32)

        # Get classifier predictions
        with torch.no_grad():
            predictions = classifier(sampled_data)

        # Calculate accuracy
        predicted_labels = predictions.argmax(dim=1)  # Get the predicted class
        acc = (predicted_labels == labels).float().mean().item() * 100
        print(f"Accuracy at scale {scale}: {acc}%")
        accuracies.append(acc)

    # Plot the results
    plt.figure(figsize=(8, 5))
    plt.plot(guidance_scales, accuracies, marker='o', linestyle='-', color='blue')
    plt.xlabel('Guidance Scale')
    plt.ylabel('Classification Accuracy (%)')
    plt.title('Effect of Guidance Scale on Classification Accuracy')
    plt.grid(True)
    plt.show()


def generate_prior_samples(num_samples=8000, n_dim=2):
    from sklearn.datasets import make_moons
    samples, _ = make_moons(n_samples=num_samples, noise=0.04, random_state=42)
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample', 'evaluate', 'train_classifier'], default='sample')
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dataset", type=str, choices=['moons'], required=True)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--n_dim", type=int, default=2)
    parser.add_argument("--n_steps", type=int, default=200)
    parser.add_argument("--lbeta", type=float, default=0.0001)
    parser.add_argument("--ubeta", type=float, default=0.02)
    args = parser.parse_args()

    utils.seed_everything(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ConditionalDDPM(n_dim=args.n_dim, n_steps=args.n_steps, num_classes=args.num_classes).to(device)
    noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, beta_start=args.lbeta, beta_end=args.ubeta)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    data_X, labels = dataset.load_dataset(args.dataset)
    labels = torch.tensor(labels, dtype=torch.long)

    dataloader = torch.utils.data.DataLoader(list(zip(data_X, labels)), batch_size=args.batch_size, shuffle=True)

    if args.mode == "train":
        trainConditional(model, noise_scheduler, dataloader, optimizer, args.epochs, "conditional_ddpm")
    elif args.mode == "train_classifier":
        classifier = SimpleClassifier(input_dim=args.n_dim, num_classes=args.num_classes).to(device)
        train_classifier(classifier, dataloader, epochs=args.epochs, lr=args.lr)
        torch.save(classifier.state_dict(), "classifier_model.pth")
    elif args.mode == "sample":
        model.load_state_dict(torch.load("conditional_ddpm_model.pth"))
        prior_samples = generate_prior_samples()
        samples = sampleCFG(model, noise_scheduler, prior_samples, labels, guidance_scale=1.0)
        np.save("conditional_ddpm_samples.npy", samples.numpy())
        print("Samples saved as conditional_ddpm_samples.npy")

    elif args.mode == "evaluate":
    # Load the trained DDPM model
        model.load_state_dict(torch.load("conditional_ddpm_model.pth"))
        model.to(device)
        
        # Load the trained classifier model
        classifier = SimpleClassifier(input_dim=args.n_dim, num_classes=args.num_classes).to(device)
        classifier.load_state_dict(torch.load("classifier_model.pth"))

        # Generate or load labels for evaluation
        if args.dataset == 'moons':
            _, labels = make_moons(n_samples=8000, noise=0.04, random_state=42)
            labels = torch.tensor(labels, dtype=torch.long).to(device)

        # Generate prior samples using `generate_prior_samples`
        prior_samples = generate_prior_samples(num_samples=len(labels), n_dim=args.n_dim)
        
        # Sample from the model using the generated prior samples
        samples = sampleConditional(model, noise_scheduler, prior_samples, labels)
        
        # Evaluate the classifier using the generated samples
        acc = evaluate_classifier(classifier, model, noise_scheduler, labels, n_dim=args.n_dim)
        
        # Print the classification accuracy
        print(f"Classification Accuracy: {acc}%")



