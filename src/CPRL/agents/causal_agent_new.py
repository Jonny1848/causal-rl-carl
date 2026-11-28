import numpy as np
import pickle
import random
from pathlib import Path
from CPRL.q_learning import QLearningAgent
from CPRL.causal.mapping_old import phi

class CausalAgent(QLearningAgent):
    def __init__(self, env, model_path, threshold=0.6, **kwargs):
        """
        Initializes the Causal Agent
        Loads the learned causal models and sets the intervention threshold
        """
        super().__init__(env, **kwargs)
        self.threshold = threshold
        self.models = self._load_models(model_path)
        print(f"[CausalAgent] Modelle geladen. Threshold = {self.threshold}")

    def _load_models(self, path):
        if not Path(path).exists():
            raise FileNotFoundError(f"Kausalmodelle nicht gefunden unter: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)

    def _get_reward_probs(self, model, relational_state):
        """
        Queries the model for P(Reward | Parents).
        Returns: (prob_positive_reward, prob_negative_reward)
        """
        # Does a table exist for 'reward'?
        # model.cpts is the dictionary {Child: {parents: [], probs: {}}}
        if 'reward' not in model.cpts:
            return 0.0, 0.0

        cpt = model.cpts['reward']
        parents = cpt['parents']

        probs_dict = cpt['probs']

        # Build query tuple based on parent order in the model
        query = []
        for p in parents:
            if p in relational_state:
                query.append(relational_state[p])
            else:
                # Missing variable in mapping -> abort prediction
                return 0.0, 0.0

        query_tuple = tuple(query)

        # Retrieve probabilities (Safe lookup: tries tuple first, then string fallback)
        outcome_probs = None

        # Option A: Direct Hit (Tuple)
        if query_tuple in probs_dict:
            outcome_probs = probs_dict[query_tuple]

        # Option B: Fallback to String (in case pickle changed tuples to strings)
        elif str(query_tuple) in probs_dict:
            outcome_probs = probs_dict[str(query_tuple)]

        # If we havent found anything -> 0.0
        if outcome_probs is None:
            return 0.0, 0.0

        # 4. Extract probablities
        # outcome_probs ist z.B. { -10: 0.8, 20: 0.2 } oder {0: 0.1}
        # Wir nutzen .get(), falls ein Key fehlt (was bei 0% Wahrscheinlichkeit passiert)
        p_positive = outcome_probs.get(20, 0.0)
        p_negative = outcome_probs.get(-10, 0.0)

        return p_positive, p_negative

    def predict(self, observation, deterministic=True):
        """
        Causal-Based Action Selection (CBAS).
        """
        # 1. Exploitation (Q-Learning)
        if deterministic or random.uniform(0, 1) > self.epsilon:
            return int(np.argmax(self.q_table[observation, :])), None

        # 2. Exploration (Causal Filter)

        # Get mapping
        rel_obj = phi(self.env, observation)
        rel_state = {
            'l_t': rel_obj.l,
            'wp_t': rel_obj.wp,
            'nw_t': rel_obj.nw
        }

        possible_actions = list(range(self.action_space))

        for action in range(self.action_space):
            # Do we have a model for this action?
            if action not in self.models:
                continue

            model = self.models[action]
            p_plus, p_minus = self._get_reward_probs(model, rel_state)
            

            # A) Shortcut: High success probability
            if p_plus > self.threshold:
                return action, None

            # B) Safety: High crash probability
            if p_minus > self.threshold:
                if action in possible_actions:
                    possible_actions.remove(action)

        # 3. Choose randomly from remaining actions
        if len(possible_actions) > 0:
            return random.choice(possible_actions), None
        else:
            return int(self.env.action_space.sample()), None
