"""
Dataset generator.

Runs the transmon solver many times with random circuit parameters and saves
every input -> output pair as one row of a table (CSV file). This table is
what the neural network will learn from.
"""

from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt

from solver import qubit_properties

# Column names of the saved table
COLUMNS = ["EJ_GHz", "EC_GHz", "EJ_over_EC",
           "f01_GHz", "anharmonicity_GHz", "log10_charge_dispersion_GHz"]


def generate_dataset(n_samples=5000,
                     ec_range=(0.15, 0.35),
                     ratio_range=(20, 80),
                     seed=42,
                     path="data/transmon_dataset.csv"):
    """
    Sample random transmons and compute their properties with the solver.

    n_samples   : how many random transmons to simulate
    ec_range    : range of the charging energy EC (GHz)
    ratio_range : range of EJ/EC; real transmons usually sit around 20-100
    seed        : fixes the random numbers, so results are reproducible
    path        : where to save the CSV file

    Why sample EC and EJ/EC instead of EJ directly?
    EJ/EC is the number that decides the physics regime (charge noise vs
    anharmonicity trade-off), so we want it spread evenly.
    """
    rng = np.random.default_rng(seed)
    EC = rng.uniform(*ec_range, n_samples)
    ratio = rng.uniform(*ratio_range, n_samples)
    EJ = ratio * EC

    rows = []
    start = time.time()
    for ej, ec, r in zip(EJ, EC, ratio):
        p = qubit_properties(ej, ec)
        # Charge dispersion spans many orders of magnitude (MHz down to Hz),
        # so we store its log10 - much easier for a neural network to learn.
        log_disp = np.log10(p["charge_dispersion_GHz"] + 1e-15)
        rows.append([ej, ec, r, p["f01_GHz"], p["anharmonicity_GHz"], log_disp])
    elapsed = time.time() - start

    data = np.array(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, delimiter=",", header=",".join(COLUMNS), comments="")

    print(f"Simulated {n_samples} transmons in {elapsed:.1f} s "
          f"({elapsed / n_samples * 1000:.2f} ms each)")
    print(f"Saved dataset to {path}")
    return data


def plot_dataset(data, path="results/dataset_overview.png"):
    """Plot the dataset: each dot is one simulated transmon."""
    EJ, EC = data[:, 0], data[:, 1]
    f01, anharm, log_disp = data[:, 3], data[:, 4] * 1000, data[:, 5]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [(f01, "Qubit frequency f01 (GHz)"),
              (anharm, "Anharmonicity (MHz)"),
              (log_disp, "log10 charge dispersion (GHz)")]
    for ax, (values, label) in zip(axes, panels):
        sc = ax.scatter(EC, EJ, c=values, s=4, cmap="viridis")
        ax.set_xlabel("EC (GHz)")
        ax.set_ylabel("EJ (GHz)")
        ax.set_title(label)
        fig.colorbar(sc, ax=ax)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"Saved overview plot to {path}")


if __name__ == "__main__":
    data = generate_dataset()
    plot_dataset(data)

    print("\nFirst 3 rows:")
    print(", ".join(COLUMNS))
    for row in data[:3]:
        print(", ".join(f"{x:.4f}" for x in row))
