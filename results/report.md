# Transmon Qubit Design Report

## 1. Design Goal
Design a transmon qubit meeting the following targets:
- **Qubit transition frequency ($f_{01}$)**: $5.0\text{ GHz} \pm 5\text{ MHz}$ ($4.995 - 5.005\text{ GHz}$)
- **Anharmonicity ($|\alpha|$)**: $\ge 200\text{ MHz}$
- **Charge dispersion ($\epsilon$)**: $< 10\text{ kHz}$

---

## 2. Methodology & Workflow
1. **Parameter Range Estimation**:
   - Transmon frequency scales approximately as $f_{01} \approx \sqrt{8 E_J E_C} - E_C$.
   - Anharmonicity satisfies $\alpha \approx -E_C$; achieving $|\alpha| \ge 200\text{ MHz}$ requires $E_C \ge 0.20\text{ GHz}$.
   - Charge dispersion decays exponentially with $E_J / E_C$; suppressing dispersion below $10\text{ kHz}$ typically necessitates $E_J / E_C \gtrsim 45-50$.
   - Selected training parameter space: $E_C \in [0.15, 0.35]\text{ GHz}$ and $E_J / E_C \in [30, 90]$.

2. **Surrogate Model Training & Validation**:
   - Generated 6,000 exact training samples via the Schrödinger solver across the target domain.
   - Trained a 128-neuron surrogate neural network for 400 epochs.
   - Evaluated accuracy in the subregion $E_C \in [0.20, 0.30]\text{ GHz}$, $E_J / E_C \in [45, 75]$:
     - $f_{01}$ mean error: $0.561\text{ MHz}$ (max error: $2.057\text{ MHz}$, well within the $5\text{ MHz}$ target window)
     - Anharmonicity mean error: $0.067\text{ MHz}$

3. **Optimization & Exact Verification**:
   - Scanned 40,000 candidate configurations using `search_designs` with the target and constraints.
   - Validated the optimal candidate using the exact Schrödinger solver (`verify_design`).

---

## 3. Final Design Parameters
- **Josephson Energy ($E_J$)**: $14.3577\text{ GHz}$
- **Charging Energy ($E_C$)**: $0.2402\text{ GHz}$
- **Ratio ($E_J / E_C$)**: $59.77$

---

## 4. Exact Properties (Schrödinger Solver)
- **Qubit Frequency ($f_{01}$)**: $4.9998\text{ GHz}$ (deviation from $5.0\text{ GHz}$: $-0.2\text{ MHz}$, within $\pm 5\text{ MHz}$ tolerance)
- **Anharmonicity ($\alpha$)**: $-271.92\text{ MHz}$ ($|\alpha| = 271.92\text{ MHz} \ge 200\text{ MHz}$)
- **Charge Dispersion**: $1.8683\text{ kHz}$ ($< 10\text{ kHz}$)

All target specifications have been verified and satisfied.
