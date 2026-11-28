# src/CPRL/q_learning.py
import numpy as np
import pickle
import random
from tqdm import tqdm


class QLearningAgent:
    def __init__(
        self,
        env,
        learning_rate=0.7,
        gamma=0.95,             # (Discount factor) how important are future rewards
        epsilon_max=1.0,        # startvalue for exploration
        epsilon_min=0.05,       # min exploration value
        epsilon_decay=0.005,    # decay rate of exploration per episode
    ):
        self.env = env
        self.lr = learning_rate
        self.gamma = gamma

        self.epsilon_max = float(epsilon_max)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon = self.epsilon_max

        # initialize Q - table
        self.state_space = env.observation_space.n              # observation space is discrete space from Gymnasium and .n is number of elements
        print("There are", self.state_space, "possible states")

        self.action_space = env.action_space.n
        print("There are", self.action_space, "possible actions")

        # fill table with zeros (state space times action space) (rows, colums)
        self.q_table = np.zeros((self.state_space, self.action_space), dtype=np.float64)

    def predict(self, observation, deterministic=True):
        """
        when deterministic=True then greedy (argmax)
        when deterministic=False: epsilon-greedy (Exploration is possible)
        """
        if deterministic or random.uniform(0, 1) > self.epsilon:
            return int(np.argmax(self.q_table[observation, :])), None #is returned in a tuple to make is copatible with other Gymnasium returns, where the second is information
        return int(self.env.action_space.sample()), None

    def learn(self, total_episodes, max_steps_per_episode=200):
        """
            max_steps_per_episode - to set a upper limit in case the agent never finishes

        Returns:
            dict with lists per episode pisode:
              - episode_returns: sum of rewards per episode
              - episode_lengths: amount of steps per episode
              - success_flags: True, when episode is finished succesfully (false if not)
              - epsilons: epsilon-value per episode
        """
        print(f"Starte Training für {total_episodes} Episoden...")

        episode_returns = []
        episode_lengths = []
        success_flags = []
        epsilons = []

        # tqdm -> progress bar in terminal
        for episode in tqdm(range(total_episodes)):
            state, _ = self.env.reset()

            # Epsilon-Decay , np.exp for exponential decay
            self.epsilon = self.epsilon_min + (self.epsilon_max - self.epsilon_min) * np.exp(-self.epsilon_decay * episode)

            epsilons.append(float(self.epsilon))

            episode_return = 0.0
            episode_steps = 0
            success = False

            terminated = False
            truncated = False

            while not (terminated or truncated) and episode_steps < max_steps_per_episode:
                # epsilon-greedy -> deterministic=False is needed for training
                action, _ = self.predict(state, deterministic=False)

                next_state, reward, terminated, truncated, _ = self.env.step(action)

                # collect episode return and steps
                episode_return += float(reward)
                episode_steps += 1

                # success when reward +20 (successful dropof) and terminated
                if terminated and reward == 20:
                    success = True


                q_value = self.q_table[state, action]
                best_next_q = np.max(self.q_table[next_state, :])

                if terminated:
                    target = reward
                else:
                    target = reward + self.gamma * best_next_q
                # - if terminated = False -> include potential future reward
                self.q_table[state, action] = q_value + self.lr * (target - q_value)

                state = next_state

            episode_returns.append(episode_return)
            episode_lengths.append(episode_steps)
            success_flags.append(bool(success))

        return {
            "episode_returns": episode_returns,
            "episode_lengths": episode_lengths,
            "success_flags": success_flags,
            "epsilons": epsilons,
        }

    @staticmethod
    def moving_average(values, window):
        values = np.asarray(values, dtype=np.float64)
        if window <= 0:
            raise ValueError("window muss > 0 sein.")
        if len(values) < window:
            return np.array([], dtype=np.float64)

        kernel = np.ones(window, dtype=np.float64) / window
        # returns: array with moving average values
        return np.convolve(values, kernel, mode="valid")

    @staticmethod
    def episodes_to_convergence_plateau(
        episode_returns,
        window=100,
        lag=50,
        epsilon=0.1,
        patience=10,
    ):
        """
        - Identifies convergence based on the stability of the Moving Average (MA).
        - Compares current MA value MA[t] with a past value MA[t - lag].
        - Change must be smaller than epsilon (tolerance threshold).
        - stability must persist for patience consecutive steps.
        - Returns the 1-based episode index where convergence started (or None) and the MA array.
        """
        ma = QLearningAgent.moving_average(episode_returns, window=window)
        if ma.size == 0:
            return None, ma

        if lag <= 0:
            raise ValueError("lag muss > 0 sein.")
        if patience <= 0:
            raise ValueError("patience muss > 0 sein.")
        if ma.size <= lag:
            # we don't have enough MA-points, to compare MA[t] and MA[t-lag]
            return None, ma

        streak = 0

        for i in range(lag, ma.size):
            diff = abs(ma[i] - ma[i - lag])

            if diff < epsilon:
                streak += 1
                if streak >= patience:
                    # Startindex of convergenz streak
                    start_idx = i - patience + 1
                    conv_episode = window + start_idx
                    return int(conv_episode), ma
            else:
                streak = 0

        return None, ma


    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.q_table = pickle.load(f)
