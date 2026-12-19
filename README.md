# Autonomous Transmon Qubit Designer

An LLM agent that designs superconducting transmon qubits on its own: it generates
physics data with an exact Schrödinger solver, trains a neural-network surrogate,
tests where that surrogate can be trusted, searches thousands of candidate designs,
and verifies the best one with exact physics before writing a report.

You give it one sentence:

```
python agent.py "Design a transmon qubit with a frequency of 5.0 GHz (within 5 MHz),
an anharmonicity of at least 200 MHz in magnitude, and a charge dispersion below 10 kHz."
```

and it plans, simulates, trains, checks, searches, verifies and reports.

## Result of an autonomous run

| Requirement | Target | Verified with exact solver |
|---|---|---|
| Qubit frequency f01 | 5.0 GHz ± 5 MHz | **4.9998 GHz** (−0.2 MHz) |
| Anharmonicity | ≥ 200 MHz | **−271.9 MHz** |
| Charge dispersion | < 10 kHz | **1.87 kHz** |

Final design: **E_J = 14.36 GHz, E_C = 0.240 GHz (E_J/E_C ≈ 60)**, a typical regime
for real transmon qubits.

Decisions the agent made by itself during this run (see `results/agent_log.json`):
- Derived the needed parameter range from transmon physics (|α| ≈ E_C requires
  E_C ≳ 0.2 GHz; low charge dispersion requires E_J/E_C ≳ 45–50) and generated
  training data for E_J/E_C = 30–90 instead of a default range.
- Increased the network size (128 neurons, 400 epochs) and checked the surrogate's
  accuracy specifically in the relevant sub-region (mean f01 error 0.56 MHz) before
  relying on it.
- Searched 40,000 candidates with the surrogate, then confirmed the best one with
  the exact solver.

The full report the agent wrote is in [`results/report.md`](results/report.md).

## How it works

```
Goal (natural language)
      │
      ▼
LLM agent (Gemini or Mistral) ── plans, decides, interprets results
      │ calls tools
      ├── generate_training_data → exact Schrödinger solver, thousands of transmons
      ├── train_surrogate_model  → neural network learns (E_J, E_C) → properties
      ├── check_model_accuracy   → compares network vs. solver in any region
      ├── search_designs         → network scans 40,000 candidates in < 1 s
      ├── verify_design          → exact solver checks the chosen design
      └── save_report            → Markdown report
```

The language model never does physics calculations itself. It decides *what* to do;
Python tools do the computing. Fast-but-approximate (surrogate) and
slow-but-exact (solver) are combined: search with the network, verify with the physics.

## The physics

A transmon is a superconducting qubit made of a Josephson junction shunted by a
capacitor. Its Hamiltonian in the charge basis is

H = 4 E_C (n − n_g)² − (E_J / 2) Σ (|n⟩⟨n+1| + |n+1⟩⟨n|)

`solver.py` builds this as a 41 × 41 matrix and diagonalises it to get the energy
levels, then computes the quantities a qubit designer cares about:

- **f01** = E₁ − E₀, the qubit frequency
- **anharmonicity** = (E₂ − E₁) − (E₁ − E₀), needed to address only the 0→1 transition
- **charge dispersion**: how much f01 shifts with stray charge n_g (sensitivity to charge noise)

The design trade-off: a large E_J/E_C suppresses charge noise exponentially but
reduces anharmonicity. The solver was validated against the analytical
approximation f01 ≈ √(8 E_J E_C) − E_C.

## The surrogate and where it fails

A small neural network (2 → 64 → 64 → 3, about 4,500 parameters, PyTorch) learns
the mapping (E_J, E_C) → (f01, anharmonicity, log₁₀ charge dispersion).
Inputs and outputs are normalised; charge dispersion is learned on a log scale
because it spans about 7 orders of magnitude.

![Dataset](results/dataset_overview.png)

Accuracy on held-out transmons and **outside** the training range
(trained on E_C = 0.15–0.35 GHz, E_J/E_C = 20–80):

| Test region | Mean f01 error | Max f01 error |
|---|---|---|
| Inside training range | 1.4 MHz | 4.4 MHz |
| E_J/E_C too large (80–120) | 13 MHz | 55 MHz |
| E_J/E_C too small (8–20) | 23 MHz | 114 MHz |
| E_C too large (0.35–0.50 GHz) | 28 MHz | 158 MHz |

![Generalisation](results/generalisation.png)

The error grows 10–100× outside the training distribution, worst towards small
E_J/E_C where the physics changes regime (towards the Cooper-pair box). This is
why the agent tracks the trained range, flags out-of-range candidates, and always
verifies with the exact solver.

## Honest limitations

- **The solver here is cheap** (about 0.1 ms per transmon), so a surrogate is not
  needed for speed in this toy problem. I chose it deliberately: cheap ground truth
  makes it possible to test the surrogate rigorously everywhere. The same pipeline
  applies to expensive simulations (e.g. 3D electromagnetic simulations of chip
  layouts) where a surrogate is what makes large design searches feasible.
- Single, fixed-frequency transmon only: no coupling to resonators, no flux tuning,
  no fabrication tolerances.
- No uncertainty estimate from the network itself yet; out-of-range detection is
  based on the training range, not on model uncertainty.

Natural next steps: ensemble-based uncertainty estimates, a coupled
transmon–resonator system, and an expensive solver where the surrogate's speed-up
actually matters.

## Project structure

| File | Purpose |
|---|---|
| `solver.py` | Exact transmon Hamiltonian, diagonalisation, qubit properties |
| `dataset.py` | Samples random transmons with the solver, saves a CSV |
| `surrogate.py` | Neural network, training loop, train/validation split |
| `evaluate.py` | In- and out-of-distribution accuracy tests |
| `tools.py` | The six tools plus their descriptions for the LLM |
| `agent.py` | Agent loop; works with Gemini or Mistral |
| `list_models.py` | Lists the models available to your API key |

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python solver.py       # check the physics
python dataset.py      # generate data
python surrogate.py    # train the network
python evaluate.py     # test generalisation
python agent.py        # let the agent design a qubit
```

Create a `.env` file for the agent:

```
LLM_PROVIDER=gemini            # or: mistral
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.8-flash
```

## About this project

Built by Pascal Slappa (M.Sc. Nanoscience, University of Kassel) as a first
end-to-end AI project combining physics simulation, machine learning and LLM agents.
Developed with AI coding assistants; the physics, design decisions and evaluation
are explained and owned by me.
