"""
File: scripts/build_relational_dataset.py

Convert the raw Taxi transition log into a relational dataset (CARL-style mapping).

Input CSV format (your existing logger):
episode,step,state,action,reward,next_state,done

Output CSV format:
episode,step,state,action,reward,next_state,done,
l_t,wp_t,nw_t,l_t1,wp_t1,nw_t1
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import gymnasium as gym

# --- Ensure we can import from the project's 'src' directory ---
ROOT_DIR = Path(__file__).resolve().parents[1]  # project root (one level above /scripts)
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from CPRL.causal.mapping_old import phi_transition  # noqa: E402


def main() -> None:
    # --- Define input/output paths ---
    input_path = ROOT_DIR / "logs" / "taxi_data_run_01.csv"
    output_path = ROOT_DIR / "logs" / "taxi_data_run_01_relational.csv"

    # --- Safety check: input must exist ---
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}\n"
            "Make sure logs/taxi_data_run_01.csv exists."
        )

    # --- Load the raw transition data ---
    df = pd.read_csv(input_path)

    # --- Validate expected schema to avoid silent errors ---
    required_cols = ["episode", "step", "state", "action", "reward", "next_state", "done"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in {input_path.name}: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )

    # --- Create a Taxi-v3 environment instance ---
    # We do NOT use it to run episodes here.
    # We only use it for:
    #   - env.unwrapped.decode(state)
    #   - env.unwrapped.P[state][action] transition table
    #   - env.unwrapped.locs
    env = gym.make("Taxi-v3")
    env.reset(seed=0)

    # --- Compute relational features row-by-row ---
    # For each transition (state -> next_state), we compute:
    #   (l_t, wp_t, nw_t) and (l_t1, wp_t1, nw_t1)
    rel_rows = []
    for _, row in df.iterrows():
        s = int(row["state"])
        s_next = int(row["next_state"])
        rel_rows.append(phi_transition(env, s, s_next))

    # Turn the list of dicts into a DataFrame
    rel_df = pd.DataFrame(rel_rows)

    # --- Merge with the original transitions ---
    out_df = pd.concat([df.reset_index(drop=True), rel_df.reset_index(drop=True)], axis=1)

    # --- Save output ---
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    print(f"[OK] Wrote relational dataset to: {output_path}")
    print(f"[OK] Rows: {len(out_df)} | Columns: {len(out_df.columns)}")


if __name__ == "__main__":
    main()
