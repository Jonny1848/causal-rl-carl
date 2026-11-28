import copy
import numpy as np
from gymnasium.envs.toy_text.taxi import TaxiEnv

class ModifiedTaxiEnv(TaxiEnv):
    """
    TaxiEnv with a single modification:
    - If a movement action (0..3) is blocked (next_state == state), reward becomes -10.
    This keeps dynamics perfectly consistent with Gymnasium's map AND renderer.
    """

    def _init_(self, render_mode=None):
        super()._init_(render_mode=render_mode)

        # Deep-copy P so we don't mutate the original class-level structure unexpectedly
        self.P = copy.deepcopy(self.P)

        # Patch rewards for blocked moves (0..3 are movement actions)
        for s in range(self.observation_space.n):
            for a in range(4):
                patched_outcomes = []
                for prob, s_next, r, done in self.P[s][a]:
                    if s_next == s:
                        r = -10
                    patched_outcomes.append((prob, s_next, r, done))
                self.P[s][a] = patched_outcomes