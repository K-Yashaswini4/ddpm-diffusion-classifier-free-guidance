import numpy as np

num_samples = np.load("albatross_prior_samples.npy").shape[0]
num_classes = 10

# Generate random labels from 0 to 9
random_labels = np.random.randint(0, num_classes, size=num_samples)
np.save("albatross_labels.npy", random_labels)

print("Generated random labels and saved to albatross_labels.npy")
