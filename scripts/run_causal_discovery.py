import sys
from pathlib import Path
import pickle



ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from CPRL.causal.learner import CausalLearner

def main():
    # 1. Define paths
    # take relational mapped dataset
    input_csv = ROOT_DIR / "logs" / "taxi_data_run_01_relational.csv"
    output_pkl = ROOT_DIR / "logs" / "causal_models.pkl"

    if not input_csv.exists():
        print(f"FEHLER: Datei nicht gefunden: {input_csv}")
        print("Bitte erst 'scripts/build_relational_dataset.py' ausführen!")
        return

    # 2. Initialise learner
    print(f"Lade Daten von {input_csv} ...")
    learner = CausalLearner(input_csv)

    # 3. Start learner
    print("Starte Causal Discovery (Exact Search) & Parameter Fitting...")
    learned_models = learner.learn_all_models()

    # 4. Save results
    print(f"Speichere gelernt Modelle nach {output_pkl} ...")
    with open(output_pkl, "wb") as f:
        pickle.dump(learned_models, f)

    print("Fertig! Die Modelle können nun vom Agenten geladen werden.")

if __name__ == "__main__":
    main()