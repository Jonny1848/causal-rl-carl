import math
import random
from typing import Optional
import numpy as np

class DataCollectionAgent:
    """
    A data collecting agent that uses both randomized and learning action selection
    for collecting transition data that will later be given to causal-learn.

    Phase 1: purely random actions to explore the environment.
    Phase 2: Q-learning with epsilon-greedy to gather more reward-relevant data.
    """
    def __init__(
        self,
        action_space_n: int,
        n_random_episodes: int = 800,
        n_learning_episodes: int = 5000,
        epsilon_phase_1: float = 1.0,
        epsilon_phase_2_start: float = 0.5,
        epsilon_phase_2_end: float = 0.05,
        decay_rate: float = 0.00091,
        max_steps: int = 150,
        Qtable=None,
        gamma: float = 0.99,
        learning_rate: float = 0.1,
    ):
       # Configuration parameters
        self.action_space_n = action_space_n
        self.n_random_episodes = n_random_episodes
        self.epsilon_phase_1 = epsilon_phase_1
        self.epsilon_phase_2_start = epsilon_phase_2_start
        self.epsilon_phase_2_end = epsilon_phase_2_end
        self.decay_rate = decay_rate
        self.max_steps = max_steps
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.n_learning_episodes = n_learning_episodes

        # Q-Tabelle (can be initiliazed here or set from the outside)
        self.Qtable = Qtable

        self.current_episode = None
        self.epsilon: float = self.epsilon_phase_1

    def begin_episode(self,episode_index) -> None:
        """
            Called at the beginning of each episode.

            - Stores episode index.
            - Computes epsilon depending on Phase 1 or Phase 2.
        """
        self.current_episode = episode_index
        self.epsilon = self._compute_epsilon(episode_index)

    def select_action(self, state) -> int:
        """
        Gibt eine Aktion zurück.
        - In der 'random phase' wählt sie z.B. zufällig.
        - In der 'learning phase' z.B. epsilon-greedy mit Qtable.
        """

         # Phase 1: pure random action selection
        if self.current_episode < self.n_random_episodes or self.Qtable is None:
            return random.randrange(self.action_space_n)

        # Phase 2: epsilon-greedy action selection
        if random.random() < self.epsilon:
            return random.randrange(self.action_space_n)  # exploration
        else:
            return int(np.argmax(self.Qtable[state, :]))  # exploitation


        
    def update(self, state, action, reward, next_state, done: bool) -> None:
        """
        Wird nach jedem env.step(...) aufgerufen.
        In der 'learning phase' machst du hier später das Q-Update.
        In der 'random phase' kann diese Methode einfach leer bleiben.
        """    
        if self.current_episode is None:
                raise RuntimeError("begin_episode(...) must be called before update().")

        # No learning in Phase 1
        if self.current_episode < self.n_random_episodes:
                return

        # Q-table must exist to perform updates
        if self.Qtable is None:
                raise ValueError("Qtable is None – cannot perform Q-learning update.")
        
         # Standard Q-learning update
        q_sa = self.Qtable[state, action]

        if done:
            q_target = reward  # terminal state
        else:
            q_next_max = np.max(self.Qtable[next_state, :])
            q_target = reward + self.gamma * q_next_max

        self.Qtable[state, action] = q_sa + self.learning_rate * (q_target - q_sa)

    def _compute_epsilon(self, episode_index: int) -> float:
        """
        Computes the epsilon value for the given episode.

        Phase 1:
            - Fixed epsilon (usually 1.0).
        Phase 2:
            - Exponential decay from epsilon_phase_2_start
              towards epsilon_phase_2_end.
        """
        # Phase 1: full exploration
        if episode_index < self.n_random_episodes:
            return self.epsilon_phase_1

        # Phase 2: exponential decay
        phase2_ep = episode_index - self.n_random_episodes
        eps = self.epsilon_phase_2_end + (
            self.epsilon_phase_2_start - self.epsilon_phase_2_end
        ) * math.exp(-self.decay_rate * phase2_ep)

        # Clamp to minimum epsilon
        return max(eps, self.epsilon_phase_2_end)

        
    
        