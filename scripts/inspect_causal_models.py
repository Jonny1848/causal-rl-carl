import sys
import pickle
import numpy as np
from pathlib import Path

# Path setup
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))


# Mapping for taxi actions (for better output)
ACTION_NAMES = {
    0: "South",
    1: "North",
    2: "East",
    3: "West",
    4: "Pickup",
    5: "Dropoff"
}


def print_dag_edges(dag_matrix, variables):
    """Converts matrix into readable edges"""
    rows, cols = np.where(dag_matrix == 1)
    if len(rows) == 0:
        print("  (Keine Kanten gefunden - Variablen scheinen unabhängig)")
        return

    for r, c in zip(rows, cols):
        source = variables[r]
        target = variables[c]
        print(f"  {source} --> {target}")


def main():
    model_path = ROOT_DIR / "logs" / "causal_models.pkl"

    if not model_path.exists():
        print("Keine Model-Datei gefunden.")
        return

    print(f"Lade Modelle von {model_path}...\n")

    with open(model_path, "rb") as f:
        models = pickle.load(f)

    # Return sorted models
    sorted_actions = sorted(models.keys())

    for action in sorted_actions:
        model = models[action]
        act_name = ACTION_NAMES.get(action, f"Action {action}")

        print(f"=== Kausalmodell für Aktion: {act_name} ({action}) ===")
        print("Gelernt Struktur (Kanten):")
        print_dag_edges(model.dag, model.variables)
        print("-" * 30)


if __name__ == "__main__":
    main()