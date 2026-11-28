"""
This file is automatically executed to sync with the leaderboard.
Do not modify! Modified files cannot be used for the leaderboard.
"""

import json

import gymnasium as gym
import mo_gymnasium
from mo_gymnasium.wrappers import LinearReward
from tqdm.auto import tqdm

from CPRL.agent import initialize_agent_policy


def run_task(agent_path, env, eval_episodes=10):
    model = initialize_agent_policy(env)  # You can define your model in this function.
    model.load(agent_path)

    episode_rewards = []
    for _ in range(eval_episodes):
        obs, _ = env.reset()
        episode_reward = 0.0
        for _ in range(10000):
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            episode_reward += reward
            if (terminated is True) or (truncated is True):
                episode_rewards.append(episode_reward)
                break

    return {"episode_rewards": episode_rewards}


def leaderboard_eval(agent_path, eval_episodes):
    out_data = {}
    env_names = ["mo-mountaincar-v0", "mo-mountaincar-3d-v0"]

    for env_name in tqdm(env_names, desc="Evaluating"):
        # print(f"Evaluating on Task {env_name}.")
        env = gym.make(env_name, render_mode=None)
        env = LinearReward(env)
        out = run_task(agent_path, env, eval_episodes)
        out_data[env_name] = out

    return out_data


if __name__ == "__main__":
    eval_config_file = "eval/eval_config.json"
    eval_output_file = "eval/eval_data.json"

    print(f"\n=== Evaluating Policy ===\n")
    print(f"Config file: {eval_config_file}")

    # Read config
    with open(eval_config_file) as ecf:
        eval_config = json.load(ecf)

    # Run evaluation
    out = leaderboard_eval(
        agent_path=eval_config["path_to_agent"],
        eval_episodes=eval_config["eval_episodes"],
    )

    # Write results to file
    with open(eval_output_file, "w") as eof:
        json.dump(out, eof)

    print("\n=== Evaluation completed ===")
