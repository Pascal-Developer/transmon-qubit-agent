"""
Transmon qubit solver.

Computes the energy levels of a transmon qubit by building its Hamiltonian
in the charge basis and diagonalising it numerically.

All energies are in GHz (energy divided by Planck's constant), which is the
standard unit in superconducting-qubit research.
"""

import numpy as np


def transmon_hamiltonian(EJ, EC, ng=0.0, n_cut=20):
    """
    Build the transmon Hamiltonian as a matrix.

    H = 4*EC*(n - ng)^2 - (EJ/2) * (|n><n+1| + |n+1><n|)

    EJ    : Josephson energy (GHz) - how strongly Cooper pairs tunnel
    EC    : charging energy (GHz)  - energy cost of adding charge
    ng    : offset charge (stray charge on the island, 0 to 1)
    n_cut : charge states from -n_cut to +n_cut are included
    """
    n = np.arange(-n_cut, n_cut + 1)          # charge states -20 ... +20
    diagonal = 4 * EC * (n - ng) ** 2          # charging energy part
    off_diagonal = -EJ / 2 * np.ones(len(n) - 1)  # tunneling part
    H = np.diag(diagonal) + np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    return H


def energy_levels(EJ, EC, ng=0.0, n_levels=3):
    """Return the lowest energy levels (GHz) of the transmon."""
    H = transmon_hamiltonian(EJ, EC, ng)
    eigenvalues = np.linalg.eigvalsh(H)        # sorted, lowest first
    return eigenvalues[:n_levels]


def qubit_properties(EJ, EC):
    """
    Compute the properties an engineer cares about:

    f01            : qubit frequency, from level 0 to level 1 (GHz)
    anharmonicity  : f12 - f01 (GHz); must be clearly negative so we can
                     drive 0->1 without accidentally exciting level 2
    charge_disp    : how much f01 changes with stray charge (GHz);
                     smaller = less sensitive to charge noise
    """
    E = energy_levels(EJ, EC, ng=0.0)
    f01 = E[1] - E[0]
    f12 = E[2] - E[1]
    anharmonicity = f12 - f01

    # Charge dispersion: compare f01 at ng = 0 and ng = 0.5 (worst case)
    E_half = energy_levels(EJ, EC, ng=0.5)
    f01_half = E_half[1] - E_half[0]
    charge_disp = abs(f01 - f01_half)

    return {
        "f01_GHz": f01,
        "anharmonicity_GHz": anharmonicity,
        "charge_dispersion_GHz": charge_disp,
    }


if __name__ == "__main__":
    # Sanity check with a typical transmon: EC = 0.25 GHz, EJ/EC = 50
    EJ, EC = 12.5, 0.25
    props = qubit_properties(EJ, EC)

    # Analytical approximation for comparison (valid when EJ >> EC)
    f01_approx = np.sqrt(8 * EJ * EC) - EC

    print(f"EJ = {EJ} GHz, EC = {EC} GHz, EJ/EC = {EJ / EC:.0f}")
    print(f"Qubit frequency f01:  {props['f01_GHz']:.4f} GHz "
          f"(approximation: {f01_approx:.4f} GHz)")
    print(f"Anharmonicity:        {props['anharmonicity_GHz'] * 1000:.1f} MHz "
          f"(approximation: {-EC * 1000:.1f} MHz)")
    print(f"Charge dispersion:    {props['charge_dispersion_GHz'] * 1e6:.2f} kHz")
