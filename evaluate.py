"""
Evaluation: how far can we trust the surrogate?

The network was trained on EC = 0.15-0.35 GHz and EJ/EC = 20-80.
Here we test it on fresh transmons
  (a) inside that range         -> "in-distribution"
  (b) outside that range         -> "out-of-distribution" (extrapolation)
and compare every prediction with the exact solver.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from solver import qubit_properties
from surrogate import load_surrogate

TRAIN_EC = (0.15, 0.35)
TRAIN_RATIO = (20, 80)


def exact_properties(EJ, EC):
    """Run the exact solver for many transmons, same output format as the network."""
    out = {"f01_GHz": [], "anharmonicity_GHz": [], "log10_charge_dispersion_GHz": []}
    for ej, ec in zip(EJ, EC):
        p = qubit_properties(ej, ec)
        out["f01_GHz"].append(p["f01_GHz"])
        out["anharmonicity_GHz"].append(p["anharmonicity_GHz"])
        out["log10_charge_dispersion_GHz"].append(
            np.log10(p["charge_dispersion_GHz"] + 1e-15))
    return {k: np.array(v) for k, v in out.items()}


def test_region(predict, ec_range, ratio_range, n=500, seed=123):
    """Compare network vs. solver for n random transmons in one region."""
    rng = np.random.default_rng(seed)
    EC = rng.uniform(*ec_range, n)
    EJ = rng.uniform(*ratio_range, n) * EC
    pred = predict(EJ, EC)
    true = exact_properties(EJ, EC)
    err_f01 = np.abs(pred["f01_GHz"] - true["f01_GHz"]) * 1000
    err_anh = np.abs(pred["anharmonicity_GHz"] - true["anharmonicity_GHz"]) * 1000
    return {
        "f01_mean_error_MHz": float(err_f01.mean()),
        "f01_max_error_MHz": float(err_f01.max()),
        "anharmonicity_mean_error_MHz": float(err_anh.mean()),
    }


def evaluate_surrogate(model_path="results/surrogate.pt",
                       plot_path="results/generalisation.png",
                       verbose=True):
    """Test the network inside and outside its training range."""
    predict = load_surrogate(model_path)

    regions = {
        "inside training range": (TRAIN_EC, TRAIN_RATIO),
        "EJ/EC too large (80-120)": (TRAIN_EC, (80, 120)),
        "EJ/EC too small (8-20)": (TRAIN_EC, (8, 20)),
        "EC too large (0.35-0.50 GHz)": ((0.35, 0.50), TRAIN_RATIO),
    }
    results = {name: test_region(predict, ec, ratio) for name, (ec, ratio) in regions.items()}

    if verbose:
        print(f"{'Region':32s} {'f01 mean err':>14s} {'f01 max err':>14s} {'anharm. err':>14s}")
        for name, r in results.items():
            print(f"{name:32s} {r['f01_mean_error_MHz']:11.2f} MHz "
                  f"{r['f01_max_error_MHz']:11.2f} MHz "
                  f"{r['anharmonicity_mean_error_MHz']:11.2f} MHz")

    # Plot: sweep EJ/EC far beyond the training range at a fixed EC
    EC_fixed = 0.25
    ratios = np.linspace(5, 150, 300)
    EJ = ratios * EC_fixed
    EC = np.full_like(ratios, EC_fixed)
    pred = predict(EJ, EC)
    true = exact_properties(EJ, EC)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    ax.axvspan(*TRAIN_RATIO, color="tab:green", alpha=0.12, label="training range")
    ax.plot(ratios, true["f01_GHz"], "k-", lw=2, label="exact solver")
    ax.plot(ratios, pred["f01_GHz"], "--", color="tab:orange", lw=2, label="neural network")
    ax.set_xlabel("EJ/EC")
    ax.set_ylabel("Qubit frequency f01 (GHz)")
    ax.set_title(f"Prediction vs. truth (EC = {EC_fixed} GHz)")
    ax.legend()

    ax = axes[1]
    err = np.abs(pred["f01_GHz"] - true["f01_GHz"]) * 1000
    ax.axvspan(*TRAIN_RATIO, color="tab:green", alpha=0.12, label="training range")
    ax.semilogy(ratios, err, color="tab:red", lw=2)
    ax.set_xlabel("EJ/EC")
    ax.set_ylabel("|error| in f01 (MHz)")
    ax.set_title("Error grows outside the training range")
    ax.legend()

    fig.tight_layout()
    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    if verbose:
        print(f"\nSaved plot to {plot_path}")
    return results


if __name__ == "__main__":
    evaluate_surrogate()
