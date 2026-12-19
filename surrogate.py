"""
Surrogate model: a small neural network that learns the transmon physics.

It learns the mapping   (EJ, EC)  ->  (f01, anharmonicity, log10 charge dispersion)
from the dataset made by dataset.py. Once trained, it predicts in microseconds
without solving the Schroedinger equation.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

INPUT_NAMES = ["EJ_GHz", "EC_GHz"]
OUTPUT_NAMES = ["f01_GHz", "anharmonicity_GHz", "log10_charge_dispersion_GHz"]


class TransmonNet(nn.Module):
    """
    The neural network: 2 inputs -> 64 neurons -> 64 neurons -> 3 outputs.

    nn.Linear is exactly "w * x + b", just with many weights at once.
    nn.SiLU is the "bend" between layers (a smooth version of the kink
    that sets negative values to zero).
    """

    def __init__(self, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, x):
        return self.layers(x)


def load_data(path="data/transmon_dataset.csv"):
    """Read the CSV and split it into inputs (EJ, EC) and outputs (3 properties)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = data[:, [0, 1]]        # EJ, EC
    Y = data[:, [3, 4, 5]]     # f01, anharmonicity, log10 charge dispersion
    return X, Y


def train_surrogate(data_path="data/transmon_dataset.csv",
                    hidden=64, epochs=300, lr=1e-3, batch_size=128, seed=0,
                    model_path="results/surrogate.pt",
                    plot_path="results/training_loss.png",
                    verbose=True):
    """Train the network and return its accuracy on data it has never seen."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    X, Y = load_data(data_path)

    # 1) Split: 80% to learn from, 20% kept aside to test honestly.
    idx = rng.permutation(len(X))
    n_train = int(0.8 * len(X))
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    # 2) Normalise: shift and scale every column to mean 0, std 1.
    #    Networks learn much better when all numbers have similar size
    #    (EJ is ~15, EC is ~0.25 - very different scales otherwise).
    x_mean, x_std = X[train_idx].mean(0), X[train_idx].std(0)
    y_mean, y_std = Y[train_idx].mean(0), Y[train_idx].std(0)

    def to_tensor(a):
        return torch.tensor(a, dtype=torch.float32)

    Xn, Yn = to_tensor((X - x_mean) / x_std), to_tensor((Y - y_mean) / y_std)
    X_train, Y_train = Xn[train_idx], Yn[train_idx]
    X_val, Y_val = Xn[val_idx], Yn[val_idx]

    # 3) Model, loss and optimiser
    model = TransmonNet(hidden)
    loss_fn = nn.MSELoss()                          # mean squared error
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)  # smart gradient descent
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"Network has {n_params} trainable parameters (weights + biases)")

    # 4) Training loop
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch_size):
            batch = perm[i:i + batch_size]
            prediction = model(X_train[batch])               # forward pass
            loss = loss_fn(prediction, Y_train[batch])       # how wrong?
            optimiser.zero_grad()
            loss.backward()                                  # compute gradients
            optimiser.step()                                 # turn the knobs

        model.eval()
        with torch.no_grad():
            train_losses.append(loss_fn(model(X_train), Y_train).item())
            val_losses.append(loss_fn(model(X_val), Y_val).item())
        if verbose and (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1:4d}: train loss {train_losses[-1]:.2e}, "
                  f"validation loss {val_losses[-1]:.2e}")

    # 5) Honest test in physical units, on the 20% the network never trained on
    with torch.no_grad():
        pred = model(X_val).numpy() * y_std + y_mean
    true = Y[val_idx]
    abs_err = np.abs(pred - true)
    metrics = {
        "f01_mean_error_MHz": float(abs_err[:, 0].mean() * 1000),
        "f01_max_error_MHz": float(abs_err[:, 0].max() * 1000),
        "anharmonicity_mean_error_MHz": float(abs_err[:, 1].mean() * 1000),
        "log10_dispersion_mean_error": float(abs_err[:, 2].mean()),
        "n_parameters": n_params,
    }

    # 6) Save the model together with the normalisation numbers
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden": hidden,
                "x_mean": x_mean, "x_std": x_std,
                "y_mean": y_mean, "y_std": y_std}, model_path)

    # 7) Plot the learning curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(train_losses, label="training data")
    ax.semilogy(val_losses, label="validation data (unseen)")
    ax.set_xlabel("Epoch (one pass through all training data)")
    ax.set_ylabel("Loss (normalised MSE)")
    ax.set_title("Training the transmon surrogate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    if verbose:
        print(f"\nSaved model to {model_path} and learning curve to {plot_path}")
        print("Accuracy on unseen transmons:")
        print(f"  f01:           mean error {metrics['f01_mean_error_MHz']:.2f} MHz "
              f"(max {metrics['f01_max_error_MHz']:.2f} MHz)")
        print(f"  anharmonicity: mean error {metrics['anharmonicity_mean_error_MHz']:.2f} MHz")
        print(f"  charge disp.:  mean error {metrics['log10_dispersion_mean_error']:.3f} "
              f"decades")
    return metrics


def load_surrogate(model_path="results/surrogate.pt"):
    """Load a trained model and return a predict(EJ, EC) function."""
    ckpt = torch.load(model_path, weights_only=False)
    model = TransmonNet(ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def predict(EJ, EC):
        """Predict properties for one or many transmons (arrays allowed)."""
        X = np.column_stack([np.atleast_1d(EJ), np.atleast_1d(EC)])
        Xn = torch.tensor((X - ckpt["x_mean"]) / ckpt["x_std"], dtype=torch.float32)
        with torch.no_grad():
            Y = model(Xn).numpy() * ckpt["y_std"] + ckpt["y_mean"]
        return {name: Y[:, i] for i, name in enumerate(OUTPUT_NAMES)}

    return predict


if __name__ == "__main__":
    train_surrogate()

    # Quick check: compare the network with the exact solver on one transmon
    from solver import qubit_properties
    predict = load_surrogate()
    EJ, EC = 12.5, 0.25
    nn_result = predict(EJ, EC)
    exact = qubit_properties(EJ, EC)
    print(f"\nCheck for EJ = {EJ}, EC = {EC}:")
    print(f"  f01:           network {nn_result['f01_GHz'][0]:.4f} GHz | "
          f"solver {exact['f01_GHz']:.4f} GHz")
    print(f"  anharmonicity: network {nn_result['anharmonicity_GHz'][0] * 1000:.1f} MHz | "
          f"solver {exact['anharmonicity_GHz'] * 1000:.1f} MHz")
