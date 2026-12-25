import os
import csv
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

# ==========================================
# General settings
# ==========================================

np.random.seed(42)
torch.manual_seed(42)

a = 0
b = 1

OUTPUT = "results"
os.makedirs(OUTPUT, exist_ok=True)

EPOCHS = 300
LR = 0.01
BATCH_SIZE = 64


# ==========================================
# Question 1: Z1 
# ==========================================

def Z1(X):
    x = X[:, 0]
    y = X[:, 1]

    # np.sinc(t) = sin(pi*t)/(pi*t)
    k = 0.1 * (a + b)

    z = np.sinc(k * x / np.pi) * \
        np.sinc(k * y / np.pi)

    return z.reshape(-1, 1)


# ==========================================
# Question 2: Z2
# ==========================================

def Z2(X):
    x = X[:, 0]
    y = X[:, 1]
    u = X[:, 2]

    z = (1 + x**2 + y**2 + u**2)**(0.5 * (a + b))
    z = z * (1.5 * (a + b))**2

    return z.reshape(-1, 1)


# ==========================================
# Generate and split data
# ==========================================

def prepare_data(func, dimensions, n=2000):

    rng = np.random.default_rng(42)

    X = rng.uniform(-10, 10, (n, dimensions))
    Y = func(X)

    indices = rng.permutation(n)

    X = X[indices]
    Y = Y[indices]

    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    X_train = X[:n_train]
    Y_train = Y[:n_train]

    X_val = X[n_train:n_train+n_val]
    Y_val = Y[n_train:n_train+n_val]

    X_test = X[n_train+n_val:]
    Y_test = Y[n_train+n_val:]

    # Normalize using training data only
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0) + 1e-8

    y_mean = Y_train.mean(axis=0)
    y_std = Y_train.std(axis=0) + 1e-8

    X_train = (X_train - x_mean) / x_std
    X_val = (X_val - x_mean) / x_std
    X_test = (X_test - x_mean) / x_std

    Y_train = (Y_train - y_mean) / y_std
    Y_val = (Y_val - y_mean) / y_std
    Y_test = (Y_test - y_mean) / y_std

    return (
        X_train, Y_train,
        X_val, Y_val,
        X_test, Y_test,
        y_std
    )


# ==========================================
# MLP Neural Network
# ==========================================

class MLP:

    def __init__(self, layers, bias=True, seed=42):

        rng = np.random.default_rng(seed)

        self.weights = []
        self.biases = []
        self.use_bias = bias

        for i in range(len(layers) - 1):

            fan_in = layers[i]
            fan_out = layers[i + 1]

            limit = np.sqrt(6 / (fan_in + fan_out))

            W = rng.uniform(
                -limit, limit,
                (fan_in, fan_out)
            )

            B = np.zeros((1, fan_out))

            self.weights.append(W)
            self.biases.append(B)

    # Forward propagation

    def forward(self, X):

        self.A = [X]

        for i in range(len(self.weights)):

            z = self.A[-1] @ self.weights[i]

            if self.use_bias:
                z = z + self.biases[i]

            # Hidden layers: TanSig
            if i < len(self.weights) - 1:
                z = np.tanh(z)

            # Output layer: Linear
            self.A.append(z)

        return self.A[-1]

    # Backpropagation

    def backward(self, Y, lr):

        n = len(Y)

        # MSE derivative
        delta = 2 * (self.A[-1] - Y) / n

        for i in reversed(range(len(self.weights))):

            dW = self.A[i].T @ delta
            dB = np.sum(delta, axis=0, keepdims=True)

            if i > 0:
                delta_prev = (
                    delta @ self.weights[i].T
                ) * (1 - self.A[i]**2)

            self.weights[i] -= lr * dW

            if self.use_bias:
                self.biases[i] -= lr * dB

            if i > 0:
                delta = delta_prev

    def predict(self, X):
        return self.forward(X)

    def loss(self, X, Y):
        return np.mean((self.predict(X) - Y)**2)


# ==========================================
# Training: BP and FBP
# ==========================================

def train(data, layers, epochs=EPOCHS,
          lr=LR, bias=True, mode="BP"):

    Xtr, Ytr, Xv, Yv, Xte, Yte, y_std = data

    model = MLP(layers, bias=bias)

    rng = np.random.default_rng(42)

    history = {
        "train": [],
        "val": [],
        "test": []
    }

    best_val = float("inf")
    best_epoch = 1
    best_weights = None
    best_biases = None

    for epoch in range(epochs):

        if mode == "FBP":

            # Full batch backpropagation
            model.forward(Xtr)
            model.backward(Ytr, lr)

        else:

            # Mini-batch backpropagation
            indices = rng.permutation(len(Xtr))

            for start in range(0, len(Xtr), BATCH_SIZE):

                batch = indices[start:start+BATCH_SIZE]

                xb = Xtr[batch]
                yb = Ytr[batch]

                model.forward(xb)
                model.backward(yb, lr)

        # Calculate MSE in original output scale
        scale = float(y_std[0]**2)

        train_loss = model.loss(Xtr, Ytr) * scale
        val_loss = model.loss(Xv, Yv) * scale
        test_loss = model.loss(Xte, Yte) * scale

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        history["test"].append(test_loss)

        # Select optimal epoch using validation data
        if val_loss < best_val:

            best_val = val_loss
            best_epoch = epoch + 1

            best_weights = [
                w.copy() for w in model.weights
            ]

            best_biases = [
                b.copy() for b in model.biases
            ]

    model.weights = best_weights
    model.biases = best_biases

    final_test = model.loss(Xte, Yte) * scale

    return history, best_epoch, final_test


# ==========================================
# Save CSV
# ==========================================

def save_csv(filename, history):

    path = os.path.join(OUTPUT, filename + ".csv")

    with open(path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Epoch", "Train MSE",
            "Validation MSE", "Test MSE"
        ])

        for i in range(len(history["train"])):

            writer.writerow([
                i + 1,
                history["train"][i],
                history["val"][i],
                history["test"][i]
            ])


# ==========================================
# Plot learning curves
# ==========================================

def plot_history(history, name, best_epoch=None):

    plt.figure(figsize=(9, 5))

    epochs = range(1, len(history["train"]) + 1)

    plt.plot(epochs, history["train"], label="Train")
    plt.plot(epochs, history["val"], label="Validation")
    plt.plot(epochs, history["test"], label="Test")

    if best_epoch is not None:

        plt.axvline(
            best_epoch,
            color="red",
            linestyle="--",
            label=f"Optimal Epoch = {best_epoch}"
        )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title(name)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, name + ".png"),
        dpi=200
    )

    plt.close()

    save_csv(name, history)


# ==========================================
# Compare learning rates
# ==========================================

def learning_rate_test(data, layers, mode, prefix):

    rates = [0.001, 0.01, 0.05, 0.1]

    plt.figure(figsize=(9, 5))

    for rate in rates:

        history, epoch, error = train(
            data,
            layers,
            lr=rate,
            mode=mode
        )

        plt.plot(
            range(1, EPOCHS + 1),
            history["val"],
            label=f"LR = {rate}"
        )

        save_csv(
            f"{prefix}_LR_{rate}",
            history
        )

        print(
            prefix,
            "LR:", rate,
            "Best epoch:", epoch,
            "Test MSE:", error
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE")
    plt.title(prefix + " Learning Rate Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, prefix + "_LearningRate.png"),
        dpi=200
    )

    plt.close()


# ==========================================
# Find optimal hidden neurons
# ==========================================

def neuron_test(data, mode, question):

    neurons = [2, 5, 10, 15, 20, 30]

    val_errors = []

    for n in neurons:

        if question == 1:
            layers = [2, n, 1]
        else:
            layers = [3, 5, n, 1]

        history, epoch, error = train(
            data,
            layers,
            mode=mode
        )

        best_val = min(history["val"])

        val_errors.append(best_val)

        save_csv(
            f"Q{question}_{mode}_Neurons_{n}",
            history
        )

        print(
            f"Q{question} {mode}",
            "Neurons:", n,
            "Best epoch:", epoch,
            "Validation MSE:", best_val
        )

    best_n = neurons[np.argmin(val_errors)]

    plt.figure(figsize=(8, 5))

    plt.plot(neurons, val_errors, "o-")

    plt.xlabel("Hidden Neurons")
    plt.ylabel("Best Validation MSE")

    plt.title(
        f"Q{question} {mode} - Optimal Neurons = {best_n}"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT,
            f"Q{question}_{mode}_OptimalNeurons.png"
        ),
        dpi=200
    )

    plt.close()

    return best_n


# ==========================================
# Question 1
# ==========================================

def question1():

    print("\n========== QUESTION 1 ==========")

    data = prepare_data(Z1, 2)

    layers = [2, 10, 1]

    # 1-1 BP with bias

    h1, e1, t1 = train(
        data, layers,
        bias=True,
        mode="BP"
    )

    plot_history(h1, "Q1_1_BP_With_Bias", e1)

    # 2-1 BP without bias

    h2, e2, t2 = train(
        data, layers,
        bias=False,
        mode="BP"
    )

    plot_history(h2, "Q1_2_BP_Without_Bias", e2)

    # Compare bias

    plt.figure(figsize=(9, 5))

    plt.plot(h1["test"], label="With Bias")
    plt.plot(h2["test"], label="Without Bias")

    plt.xlabel("Epoch")
    plt.ylabel("Test MSE")
    plt.title("Q1 - Bias Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, "Q1_Bias_Comparison.png"),
        dpi=200
    )

    plt.close()

    # 1-3 Optimal neurons and epochs

    neuron_test(data, "BP", 1)

    # 1-4 Learning rate

    learning_rate_test(data, layers, "BP", "Q1_BP")

    # 1-5 Full Backpropagation

    hf, ef, tf = train(
        data, layers,
        bias=True,
        mode="FBP"
    )

    plot_history(hf, "Q1_5_FBP", ef)

    neuron_test(data, "FBP", 1)

    learning_rate_test(
        data, layers, "FBP", "Q1_FBP"
    )

    # BP vs FBP

    compare_methods(h1, hf, "Q1_BP_vs_FBP")

    print("BP with bias:", t1, "Epoch:", e1)
    print("BP without bias:", t2, "Epoch:", e2)
    print("FBP:", tf, "Epoch:", ef)


# ==========================================
# Compare BP and FBP
# ==========================================

def compare_methods(bp, fbp, name):

    plt.figure(figsize=(9, 5))

    plt.plot(bp["test"], label="BP Test")
    plt.plot(fbp["test"], label="FBP Test")

    plt.xlabel("Epoch")
    plt.ylabel("Test MSE")
    plt.title(name)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, name + ".png"),
        dpi=200
    )

    plt.close()


# ==========================================
# Question 2
# ==========================================

def question2():

    print("\n========== QUESTION 2 ==========")

    data = prepare_data(Z2, 3)

    # Two hidden layers
    # First hidden layer: 5 neurons

    layers = [3, 5, 10, 1]

    # 2-1 BP

    hb, eb, tb = train(
        data, layers,
        bias=True,
        mode="BP"
    )

    plot_history(hb, "Q2_1_BP", eb)

    # 2-2 Optimal neurons and epochs

    neuron_test(data, "BP", 2)

    # 2-3 Learning rate

    learning_rate_test(
        data, layers, "BP", "Q2_BP"
    )

    # 2-4 FBP

    hf, ef, tf = train(
        data, layers,
        bias=True,
        mode="FBP"
    )

    plot_history(hf, "Q2_4_FBP", ef)

    neuron_test(data, "FBP", 2)

    learning_rate_test(
        data, layers, "FBP", "Q2_FBP"
    )

    compare_methods(hb, hf, "Q2_BP_vs_FBP")

    print("BP Test MSE:", tb, "Epoch:", eb)
    print("FBP Test MSE:", tf, "Epoch:", ef)


# ==========================================
# Question 3: AE and DAE on MNIST
# ==========================================

class AutoEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid()
        )

        # Classification head
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):

        features = self.encoder(x)

        reconstruction = self.decoder(features)

        reconstruction = reconstruction.reshape(
            -1, 1, 28, 28
        )

        classification = self.classifier(features)

        return reconstruction, classification


# ==========================================
# Gaussian Noise
# ==========================================

def add_noise(x, sigma=0.3):

    noise = torch.randn_like(x) * sigma

    return torch.clamp(x + noise, 0, 1)


# ==========================================
# Train AE and DAE
# ==========================================

def train_autoencoder(model, loader, denoising=False,
                      epochs=15):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()

    losses = []

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            if denoising:
                inputs = add_noise(images)
            else:
                inputs = images

            optimizer.zero_grad()

            reconstructed, logits = model(inputs)

            reconstruction_loss = mse(
                reconstructed, images
            )

            classification_loss = ce(logits, labels)

            loss = (
                reconstruction_loss
                + 0.1 * classification_loss
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(images)

        average_loss = total_loss / len(loader.dataset)

        losses.append(average_loss)

        print(
            f"Epoch {epoch+1}/{epochs} "
            f"Loss: {average_loss:.6f}"
        )

    return losses


# ==========================================
# Evaluate AE and DAE
# ==========================================

def evaluate(model, loader, sigma=0.3):

    device = next(model.parameters()).device

    model.eval()

    total_mse = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            noisy = add_noise(images, sigma)

            reconstructed, logits = model(noisy)

            total_mse += torch.sum(
                (reconstructed - images)**2
            ).item()

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += len(images)

    mse = total_mse / (total * 784)

    accuracy = 100 * correct / total

    return mse, accuracy


# ==========================================
# Plot reconstructed images
# ==========================================

def plot_images(ae, dae, loader):

    images, labels = next(iter(loader))

    images = images[:8]

    device = next(ae.parameters()).device

    images = images.to(device)

    noisy = add_noise(images)

    ae.eval()
    dae.eval()

    with torch.no_grad():

        ae_output, _ = ae(noisy)
        dae_output, _ = dae(noisy)

    rows = [
        images.cpu(),
        noisy.cpu(),
        ae_output.cpu(),
        dae_output.cpu()
    ]

    names = [
        "Original",
        "Gaussian Noise",
        "AE",
        "DAE"
    ]

    fig, axes = plt.subplots(4, 8, figsize=(14, 7))

    for i in range(4):

        for j in range(8):

            axes[i, j].imshow(
                rows[i][j].squeeze(),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            axes[i, j].axis("off")

            if j == 0:
                axes[i, j].set_title(names[i])

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, "Q3_Image_Comparison.png"),
        dpi=200
    )

    plt.close()


# ==========================================
# Question 3
# ==========================================

def question3():

    print("\n========== QUESTION 3 ==========")

    transform = transforms.ToTensor()

    train_set = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_set = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=128,
        shuffle=True
    )

    test_loader = DataLoader(
        test_set,
        batch_size=256,
        shuffle=False
    )

    ae = AutoEncoder()
    dae = AutoEncoder()

    # Same initial weights
    dae.load_state_dict(ae.state_dict())

    print("\nTraining AE")

    ae_loss = train_autoencoder(
        ae, train_loader,
        denoising=False
    )

    print("\nTraining DAE")

    dae_loss = train_autoencoder(
        dae, train_loader,
        denoising=True
    )

    # Save models

    torch.save(
        ae.state_dict(),
        os.path.join(OUTPUT, "AE.pth")
    )

    torch.save(
        dae.state_dict(),
        os.path.join(OUTPUT, "DAE.pth")
    )

    # Training loss plot

    plt.figure(figsize=(8, 5))

    plt.plot(ae_loss, label="AE")
    plt.plot(dae_loss, label="DAE")

    plt.xlabel("Epoch")
    plt.ylabel("Total Training Loss")
    plt.title("Q3 - AE vs DAE Training")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, "Q3_Training_Loss.png"),
        dpi=200
    )

    plt.close()

    # Compare different noise levels

    sigmas = [0.0, 0.1, 0.2, 0.3, 0.5]

    ae_mse = []
    dae_mse = []

    ae_acc = []
    dae_acc = []

    with open(
        os.path.join(OUTPUT, "Q3_Results.csv"),
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Noise Sigma",
            "AE MSE",
            "DAE MSE",
            "AE Accuracy",
            "DAE Accuracy"
        ])

        for sigma in sigmas:

            # Same noise for both models
            torch.manual_seed(42)

            m1, a1 = evaluate(
                ae, test_loader, sigma
            )

            torch.manual_seed(42)

            m2, a2 = evaluate(
                dae, test_loader, sigma
            )

            ae_mse.append(m1)
            dae_mse.append(m2)

            ae_acc.append(a1)
            dae_acc.append(a2)

            writer.writerow([
                sigma, m1, m2, a1, a2
            ])

            print(
                f"Noise={sigma} | "
                f"AE MSE={m1:.6f} | "
                f"DAE MSE={m2:.6f} | "
                f"AE Acc={a1:.2f}% | "
                f"DAE Acc={a2:.2f}%"
            )

    # Reconstruction error comparison

    plt.figure(figsize=(8, 5))

    plt.plot(sigmas, ae_mse, "o-", label="AE")
    plt.plot(sigmas, dae_mse, "o-", label="DAE")

    plt.xlabel("Gaussian Noise Sigma")
    plt.ylabel("Reconstruction MSE")
    plt.title("Q3 - Denoising Performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, "Q3_Denoising_MSE.png"),
        dpi=200
    )

    plt.close()

    # Classification accuracy comparison

    plt.figure(figsize=(8, 5))

    plt.plot(sigmas, ae_acc, "o-", label="AE")
    plt.plot(sigmas, dae_acc, "o-", label="DAE")

    plt.xlabel("Gaussian Noise Sigma")
    plt.ylabel("Accuracy (%)")
    plt.title("Q3 - Classification Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT, "Q3_Accuracy.png"),
        dpi=200
    )

    plt.close()

    plot_images(ae, dae, test_loader)


# ==========================================
# Main
# ==========================================

if __name__ == "__main__":

    question1()
    question2()
    question3()

    print("\nAll results saved in results folder.")