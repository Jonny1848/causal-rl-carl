import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]  # project root
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import numpy as np

from CPRL.envs import ModifiedTaxiEnv

from CPRL.agents.data_collection_agent import DataCollectionAgent
from CPRL.data.logger import DataLogger

# Log file for transition information
logger = DataLogger(save_path="logs/taxi_data_run_01.csv")

env = ModifiedTaxiEnv()

# Initialize agent with environments action space and zero-filled Qtable
agent = DataCollectionAgent(
    action_space_n= env.action_space.n,
    Qtable = np.zeros((env.observation_space.n, env.action_space.n))
)

# Phase 1: random action selection for transition data
for episode in range(agent.n_random_episodes):
    state, info = env.reset()
    done = False
    agent.begin_episode(episode)
    step = 0

    
    while not done and step < agent.max_steps:
        # Agent chooses an action (Phase 1: purely random inside the agent)
        action = agent.select_action(state)

        # Environment executes the action
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

         # Logging call
        logger.log_step(
            episode=episode,
            step=step,
            state=state,
            action=action,
            reward=reward,
            next_state=new_state,
            done=done,
        )

        # Agent optionally updates its internal Q-table
        agent.update(state, action, reward, new_state, done)

        # Move to next state
        state = new_state
        step += 1


# Phase 2: Q-learning with epsilon-greedy
for episode in range(agent.n_random_episodes, agent.n_random_episodes + agent.n_learning_episodes):
    state, info = env.reset()
    done = False
    agent.begin_episode(episode)
    step = 0

    while not done and step < agent.max_steps:
        action = agent.select_action(state)
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

         # Logging call
        logger.log_step(
            episode=episode,
            step=step,
            state=state,
            action=action,
            reward=reward,
            next_state=new_state,
            done=done,
        )

        # Now update() will actually perform Q-learning, because episode >= n_random_episodes.
        agent.update(state, action, reward, new_state, done)

        state = new_state
        step += 1
logger.flush()


      
    



