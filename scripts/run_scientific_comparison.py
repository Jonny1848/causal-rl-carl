import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from CPRL.envs import ModifiedTaxiEnv

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from CPRL.q_learning import QLearningAgent
from CPRL.agents.causal_agent_new import CausalAgent


def run_multiple_runs(agent_class, env_name, n_runs, n_episodes, label, **agent_kwargs):
    """
        Executes n_runs and collects the returns.
        Returns a matrix (n_runs x n_episodes).
    """
    all_returns = []
    print(f"\n--- Starte {n_runs} Runs für: {label} ---")

    for run_idx in range(n_runs):
        env = ModifiedTaxiEnv()

        # Initialize agent (kwargs passes parameters like model_path)
        agent = agent_class(env, **agent_kwargs)

        metrics = agent.learn(total_episodes=n_episodes)
        all_returns.append(metrics["episode_returns"])

        print(f"Run {run_idx + 1}/{n_runs} fertig.")

    return np.array(all_returns)


def smooth_curve(data_matrix, window=50):
    """
        Calculates Mean and SEM (Standard Error) with smoothing.
    """
    # 1. Smooth per run (Moving Average)
    smoothed_runs = []
    for run in data_matrix:
        # Simple Moving Average
        kernel = np.ones(window) / window
        s = np.convolve(run, kernel, mode='valid')
        smoothed_runs.append(s)

    smoothed_matrix = np.vstack(smoothed_runs)

    # 2. Calculate statistics
    mean = smoothed_matrix.mean(axis=0)
    std = smoothed_matrix.std(axis=0, ddof=1)
    sem = std / np.sqrt(len(smoothed_matrix))

    return mean, sem


def main():
    env_name = "Taxi-v3"
    n_runs = 20
    n_episodes = 300
    window = 20

    model_path = ROOT_DIR / "logs" / "causal_models.pkl"

    #Standard Q-Learning
    returns_ql = run_multiple_runs(
        QLearningAgent, env_name, n_runs, n_episodes, "Q-Learning",
        learning_rate=0.7, epsilon_max=1.0, epsilon_decay=0.01, epsilon_min=0.01
    )

    #Causal Agent
    returns_carl = run_multiple_runs(
        CausalAgent, env_name, n_runs, n_episodes, "CARL Agent",
        model_path=model_path, threshold=0.6,  # Threshold evtl. anpassen
        learning_rate=0.7, epsilon_max=1.0, epsilon_decay=0.01, epsilon_min=0.01
    )
    # PLOTTING
    print("\nErstelle Plot...")

    # Smooth data and calculate statistics
    mean_ql, sem_ql = smooth_curve(returns_ql, window)
    mean_carl, sem_carl = smooth_curve(returns_carl, window)

    # X-Achse anpassen (wegen Glättung fehlen am Anfang 'window' Punkte)
    x = np.arange(window, window + len(mean_ql))

    plt.figure(figsize=(10, 6))

    # Q-Learning Plot (Blue)
    plt.plot(x, mean_ql, label="Standard Q-Learning", color="blue", linewidth=2)
    plt.fill_between(x, mean_ql - sem_ql, mean_ql + sem_ql, color="blue", alpha=0.2)

    # CARL Plot (Red)
    plt.plot(x, mean_carl, label="Causal Agent (CARL)", color="red", linewidth=2)
    plt.fill_between(x, mean_carl - sem_carl, mean_carl + sem_carl, color="red", alpha=0.2)

    plt.title(f"Performance Vergleich ({n_runs} Runs, Mean ± SEM)")
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_file = ROOT_DIR / "figures" / "scientific_comparison_th.0,6.png"
    plt.savefig(output_file)
    print(f"Plot gespeichert unter: {output_file}")
    plt.show()


if __name__ == "__main__":
    main()