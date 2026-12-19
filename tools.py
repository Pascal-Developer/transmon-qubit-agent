"""
Tools for the agent.

Each tool is a normal Python function that returns a small dictionary.
TOOL_SCHEMAS describes every tool in a format the language model understands
(name, what it does, which arguments it takes). The model reads these
descriptions to decide which tool to call - so the descriptions matter.
"""

import json
from pathlib import Path

import numpy as np

from dataset import generate_dataset
from surrogate import train_surrogate, load_surrogate
from solver import qubit_properties
from evaluate import test_region

STATE_PATH = Path("results/state.json")


# ---------------------------------------------------------------------------
# State: remembers which parameter range the current network was trained on
# ---------------------------------------------------------------------------

def _load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {}


def _save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------

def generate_training_data(n_samples=5000, ec_min=0.15, ec_max=0.35,
                           ratio_min=20, ratio_max=80):
    """Simulate random transmons with the exact solver and save them."""
    generate_dataset(n_samples=int(n_samples), ec_range=(ec_min, ec_max),
                     ratio_range=(ratio_min, ratio_max))
    state = _load_state()
    state["data_range"] = {"ec_min": ec_min, "ec_max": ec_max,
                           "ratio_min": ratio_min, "ratio_max": ratio_max}
    state["model_trained"] = False
    _save_state(state)
    return {"status": "ok", "n_samples": int(n_samples),
            "range": state["data_range"]}


def train_surrogate_model(hidden_size=64, epochs=300):
    """Train the neural network on the current dataset and report its accuracy."""
    state = _load_state()
    if "data_range" not in state:
        return {"status": "error",
                "message": "No dataset yet. Call generate_training_data first."}
    metrics = train_surrogate(hidden=int(hidden_size), epochs=int(epochs),
                              verbose=False)
    state["model_trained"] = True
    state["trained_range"] = state["data_range"]
    _save_state(state)
    return {"status": "ok",
            "f01_mean_error_MHz": round(metrics["f01_mean_error_MHz"], 3),
            "f01_max_error_MHz": round(metrics["f01_max_error_MHz"], 3),
            "anharmonicity_mean_error_MHz": round(metrics["anharmonicity_mean_error_MHz"], 3),
            "trained_range": state["trained_range"]}


def check_model_accuracy(ec_min, ec_max, ratio_min, ratio_max):
    """Compare network vs. exact solver on 300 fresh transmons in a given region."""
    state = _load_state()
    if not state.get("model_trained"):
        return {"status": "error", "message": "No trained model. Train one first."}
    predict = load_surrogate()
    r = test_region(predict, (ec_min, ec_max), (ratio_min, ratio_max), n=300)
    return {"status": "ok",
            "region": {"ec_min": ec_min, "ec_max": ec_max,
                       "ratio_min": ratio_min, "ratio_max": ratio_max},
            "f01_mean_error_MHz": round(r["f01_mean_error_MHz"], 3),
            "f01_max_error_MHz": round(r["f01_max_error_MHz"], 3),
            "anharmonicity_mean_error_MHz": round(r["anharmonicity_mean_error_MHz"], 3),
            "trained_range": state["trained_range"]}


def search_designs(target_f01_GHz, min_abs_anharmonicity_MHz=0.0,
                   max_charge_dispersion_kHz=1e9,
                   ec_min=None, ec_max=None, ratio_min=None, ratio_max=None):
    """
    Use the fast neural network to scan 40,000 candidate transmons and
    return the 3 that best match the target while meeting the constraints.
    """
    state = _load_state()
    if not state.get("model_trained"):
        return {"status": "error", "message": "No trained model. Train one first."}
    tr = state["trained_range"]
    ec_min = tr["ec_min"] if ec_min is None else ec_min
    ec_max = tr["ec_max"] if ec_max is None else ec_max
    ratio_min = tr["ratio_min"] if ratio_min is None else ratio_min
    ratio_max = tr["ratio_max"] if ratio_max is None else ratio_max

    EC_grid, R_grid = np.meshgrid(np.linspace(ec_min, ec_max, 200),
                                  np.linspace(ratio_min, ratio_max, 200))
    EC, ratio = EC_grid.ravel(), R_grid.ravel()
    EJ = ratio * EC

    p = load_surrogate()(EJ, EC)
    f01 = p["f01_GHz"]
    anharm_MHz = p["anharmonicity_GHz"] * 1000
    disp_kHz = 10 ** p["log10_charge_dispersion_GHz"] * 1e6

    ok = (np.abs(anharm_MHz) >= min_abs_anharmonicity_MHz) & \
         (disp_kHz <= max_charge_dispersion_kHz)
    if not ok.any():
        return {"status": "no_candidates",
                "message": "No design in this range meets the constraints. "
                           "Try a different parameter range or relax constraints."}

    idx = np.where(ok)[0]
    best = idx[np.argsort(np.abs(f01[idx] - target_f01_GHz))[:3]]
    candidates = []
    for i in best:
        inside = (tr["ec_min"] <= EC[i] <= tr["ec_max"]) and \
                 (tr["ratio_min"] <= ratio[i] <= tr["ratio_max"])
        candidates.append({
            "EJ_GHz": round(float(EJ[i]), 4), "EC_GHz": round(float(EC[i]), 4),
            "EJ_over_EC": round(float(ratio[i]), 2),
            "predicted_f01_GHz": round(float(f01[i]), 4),
            "predicted_anharmonicity_MHz": round(float(anharm_MHz[i]), 2),
            "predicted_charge_dispersion_kHz": round(float(disp_kHz[i]), 4),
            "inside_trained_range": bool(inside)})
    return {"status": "ok", "n_scanned": int(len(EC)), "candidates": candidates}


def verify_design(EJ_GHz, EC_GHz):
    """Check one design with the exact (slow, trustworthy) solver."""
    p = qubit_properties(EJ_GHz, EC_GHz)
    return {"status": "ok", "EJ_GHz": EJ_GHz, "EC_GHz": EC_GHz,
            "EJ_over_EC": round(EJ_GHz / EC_GHz, 2),
            "exact_f01_GHz": round(p["f01_GHz"], 4),
            "exact_anharmonicity_MHz": round(p["anharmonicity_GHz"] * 1000, 2),
            "exact_charge_dispersion_kHz": round(p["charge_dispersion_GHz"] * 1e6, 4)}


def save_report(markdown_text):
    """Save the final design report as a Markdown file."""
    path = Path("results/report.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown_text, encoding="utf-8")
    return {"status": "ok", "saved_to": str(path)}


# Name -> function, so the agent loop can call a tool by its name
TOOLS = {
    "generate_training_data": generate_training_data,
    "train_surrogate_model": train_surrogate_model,
    "check_model_accuracy": check_model_accuracy,
    "search_designs": search_designs,
    "verify_design": verify_design,
    "save_report": save_report,
}


# ---------------------------------------------------------------------------
# Tool descriptions for the language model (JSON schema format)
# ---------------------------------------------------------------------------

def _tool(name, description, properties, required):
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": {"type": "object", "properties": properties,
                                        "required": required}}}


_num = {"type": "number"}

TOOL_SCHEMAS = [
    _tool("generate_training_data",
          "Simulate random transmon qubits with the exact Schroedinger solver and save "
          "them as training data. EC is the charging energy in GHz, ratio is EJ/EC. "
          "The network will only be reliable inside the range you choose here.",
          {"n_samples": {"type": "integer", "description": "Number of transmons, e.g. 5000"},
           "ec_min": _num, "ec_max": _num, "ratio_min": _num, "ratio_max": _num},
          ["ec_min", "ec_max", "ratio_min", "ratio_max"]),
    _tool("train_surrogate_model",
          "Train the neural-network surrogate on the current training data. Returns its "
          "error on held-out transmons and the parameter range it was trained on.",
          {"hidden_size": {"type": "integer", "description": "Neurons per layer, default 64"},
           "epochs": {"type": "integer", "description": "Training passes, default 300"}},
          []),
    _tool("check_model_accuracy",
          "Measure the network's real error against the exact solver in any parameter "
          "region, including outside the trained range. Use this before trusting the "
          "network in a new region.",
          {"ec_min": _num, "ec_max": _num, "ratio_min": _num, "ratio_max": _num},
          ["ec_min", "ec_max", "ratio_min", "ratio_max"]),
    _tool("search_designs",
          "Scan 40,000 candidate transmons with the fast network and return the 3 whose "
          "predicted qubit frequency is closest to the target while meeting the "
          "constraints. By default it searches the trained range; you can give another "
          "range, but predictions outside the trained range are unreliable.",
          {"target_f01_GHz": {"type": "number", "description": "Target qubit frequency"},
           "min_abs_anharmonicity_MHz": {"type": "number",
                                         "description": "Minimum |anharmonicity|, e.g. 200"},
           "max_charge_dispersion_kHz": {"type": "number",
                                         "description": "Maximum charge dispersion, e.g. 10"},
           "ec_min": _num, "ec_max": _num, "ratio_min": _num, "ratio_max": _num},
          ["target_f01_GHz"]),
    _tool("verify_design",
          "Compute the exact properties of one design with the Schroedinger solver. "
          "Always verify the final design with this tool.",
          {"EJ_GHz": _num, "EC_GHz": _num},
          ["EJ_GHz", "EC_GHz"]),
    _tool("save_report",
          "Save the final design report (Markdown) once the design is verified.",
          {"markdown_text": {"type": "string"}},
          ["markdown_text"]),
]


# ---------------------------------------------------------------------------
# Manual test: call the tools by hand, in the order an agent might
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    def show(name, result):
        print(f"\n>>> {name}")
        print(json.dumps(result, indent=2))

    show("generate_training_data",
         generate_training_data(ec_min=0.15, ec_max=0.35, ratio_min=20, ratio_max=80))
    show("train_surrogate_model", train_surrogate_model())
    show("search_designs",
         search_designs(target_f01_GHz=5.0, min_abs_anharmonicity_MHz=200,
                        max_charge_dispersion_kHz=10))
    best = search_designs(5.0, 200, 10)["candidates"][0]
    show("verify_design", verify_design(best["EJ_GHz"], best["EC_GHz"]))
    show("check_model_accuracy (outside trained range)",
         check_model_accuracy(0.15, 0.35, 80, 120))
