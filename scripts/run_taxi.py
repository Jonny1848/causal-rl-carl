# File: scripts/run_taxi.py

import sys
from pathlib import Path

from CPRL.envs import ModifiedTaxiEnv

ROOT_DIR = Path(__file__).resolve().parents[1]  # project root
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import os
import random
import gymnasium as gym
import numpy as np
import imageio
import matplotlib.pyplot as plt

from CPRL.q_learning import QLearningAgent


def set_all_seeds(seed: int):

    random.seed(seed)
    np.random.seed(seed)


def record_video(env, agent, out_directory, fps=4):

    images = []
    terminated = False
    truncated = False

    state, _ = env.reset()
    images.append(env.render())

    print(f"Nehme Video auf... Speichere in {out_directory}")

    while not (terminated or truncated):
        action, _ = agent.predict(state, deterministic=True)
        state, reward, terminated, truncated, _ = env.step(action)
        images.append(env.render())

    imageio.mimsave(out_directory, [np.array(img) for img in images], fps=fps)
    print("Video erfolgreich gespeichert!")


def plot_mean_reward_with_sem(mean_curve, sem_curve, out_path, window, conv_episode=None):

    episodes = np.arange(window, window + len(mean_curve))

    plt.figure()
    plt.plot(episodes, mean_curve, linewidth=2, label="Mean Reward (over runs)")
    plt.fill_between(
        episodes,
        mean_curve - sem_curve,
        mean_curve + sem_curve,
        alpha=0.2,
        label="± SEM"
    )

    if conv_episode is not None:
        plt.axvline(conv_episode, linestyle="--", linewidth=2, label=f"Convergence @ ep {conv_episode}")

    plt.xlabel("Episode")
    plt.ylabel("Average Reward per Episode")
    plt.title("Q-Learning: Average Reward per Episode (mean ± SEM)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():

    n_runs = 10

    n_episodes = 5000

    window = 100

    lag = 50
    epsilon = 0.1
    patience = 10

    base_seed = 0

    os.makedirs("logs", exist_ok=True)
    os.makedirs("figures", exist_ok=True)


    all_returns = []
    convergence_episodes = []
    run_scores_for_selection = []
    best_agent = None
    best_score = -float("inf")

    print(f"Starte Experiment: n_runs={n_runs}, n_episodes={n_episodes}")

    for run_idx in range(n_runs):
        seed = base_seed + run_idx
        print(f"\n--- Run {run_idx + 1}/{n_runs} (seed={seed}) ---")

        # Setting seeds
        set_all_seeds(seed)

        # Environment set to ModifiedEnv
        env = ModifiedTaxiEnv(render_mode="rgb_array")

        # Set gymnasium seeds
        env.action_space.seed(seed)
        env.reset(seed=seed)

        # Initilalize new agent
        agent = QLearningAgent(
            env,
            learning_rate=0.7,
            gamma=0.95,
            epsilon_max=1.0,
            epsilon_decay=0.005,
            epsilon_min=0.05
        )

        # Trainieren (liefert u.a. episode_returns)
        metrics = agent.learn(total_episodes=n_episodes)

        returns = metrics["episode_returns"]
        all_returns.append(returns)


        # Chart 2
        conv_ep, ma = QLearningAgent.episodes_to_convergence_plateau(
            episode_returns=returns,
            window=window,
            lag=lag,
            epsilon=epsilon,
            patience=patience
        )
        convergence_episodes.append(conv_ep)

        if conv_ep is None:
            print(f"[Metrik 2] Plateau-Konvergenz NICHT erreicht "
                  f"(window={window}, lag={lag}, epsilon={epsilon}, patience={patience}).")
        else:
            print(f"[Metrik 2] Plateau-Konvergenz erreicht ab Episode {conv_ep} "
                  f"(window={window}, lag={lag}, epsilon={epsilon}, patience={patience}).")

        if ma.size > 0:
            final_ma = float(ma[-1])
        else:
            final_ma = float(np.mean(returns))  # Fallback

        run_scores_for_selection.append(final_ma)

        if final_ma > best_score:
            best_score = final_ma
            best_agent = agent  # wir behalten den Agenten mit der besten finalen MA-Performance


    # Chart 1: Mean Reward per Episode over Run
    ma_runs = []
    for r in all_returns:
        ma_r = QLearningAgent.moving_average(r, window=window)
        ma_runs.append(ma_r)


    ma_matrix = np.vstack(ma_runs)  # Shape: (n_runs, L)

    mean_curve = ma_matrix.mean(axis=0)

    # SEM = Standardfehler des Mittelwerts: std / sqrt(n_runs)
    std_curve = ma_matrix.std(axis=0, ddof=1) if n_runs > 1 else np.zeros_like(mean_curve)
    sem_curve = std_curve / np.sqrt(n_runs) if n_runs > 1 else np.zeros_like(mean_curve)


    conv_eps_valid = [c for c in convergence_episodes if c is not None]
    if len(conv_eps_valid) > 0:
        conv_marker = int(np.median(conv_eps_valid))
    else:
        conv_marker = None

    # --------------------------------------------
    # Return: Chart 1 & Chart 2 (statistics)
    # --------------------------------------------
    print("\n========== Ergebnis (über alle Runs) ==========")
    print(f"[Metrik 1] Avg Reward pro Episode (repräsentativ): als Kurve im Plot (mean ± SEM).")

    if len(conv_eps_valid) == 0:
        print("[Metrik 2] Plateau-Konvergenz: in keinem Run erreicht.")
    else:
        print(f"[Metrik 2] Plateau-Konvergenz (Episoden):")
        print(f"  - Median: {int(np.median(conv_eps_valid))}")
        print(f"  - Mean:   {float(np.mean(conv_eps_valid)):.1f}")
        print(f"  - Std:    {float(np.std(conv_eps_valid, ddof=1)):.1f}" if len(conv_eps_valid) > 1 else "  - Std:    0.0 (nur 1 Wert)")

    # --------------------------------------------
    # Plot: Mean ± SEM Curve (Paper-Style)
    # --------------------------------------------
    out_plot = "figures/q_learning_avg_reward_mean_sem.png"
    plot_mean_reward_with_sem(
        mean_curve=mean_curve,
        sem_curve=sem_curve,
        out_path=out_plot,
        window=window,
        conv_episode=conv_marker
    )
    print(f"[Plot] {out_plot} gespeichert.")

    # Record GIF
    if best_agent is not None:

        env_gif = ModifiedTaxiEnv(render_mode="rgb_array")
        record_video(env_gif, best_agent, "figures/taxi_result.gif", fps=4)
        print("[GIF] figures/taxi_result.gif gespeichert.")


if __name__ == "__main__":
    main()
