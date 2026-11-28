import numpy as np
import csv as csv
from dataclasses import dataclass
from typing import List


@dataclass
class Transition:

    """Single environment transition."""

    episode: int
    step: int
    state: int         # Taxi-v3 state index
    action: int
    reward: float
    next_state: int
    done: bool


class DataLogger:
    """
    Collects transitions during data collection runs and can save them to disk.
    Later, this logged data will be transformed into a matrix for causal-learn.
    """

    def __init__(self, save_path: str):
        self.save_path = save_path
        self.transitions: List[Transition] = []

    def log_step(
        self,
        episode: int,
        step: int,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> None:
        
        # Store a single transition in memory.
        transition = Transition(episode=episode,step=step,state=state,action=action,reward=reward,next_state=next_state,done=done)
        self.transitions.append(transition)
        

    def flush(self) -> None:
        """
        Persist all collected transitions to a CSV file.

        The CSV will contain one row per transition with the columns:
        episode, step, state, action, reward, next_state, done
        """
        if not self.transitions:
            # Nothing to save
            return

        # Ensure the file has a .csv extension (optional, but helpful)
        if not self.save_path.endswith(".csv"):
            file_path = self.save_path + ".csv"
        else:
            file_path = self.save_path

        # Write CSV file
        with open(file_path, mode="w", newline="") as f:
            writer = csv.writer(f)

            # Header row
            writer.writerow(
                ["episode", "step", "state", "action", "reward", "next_state", "done"]
            )

            # One row per transition
            for t in self.transitions:
                writer.writerow(
                    [
                        t.episode,
                        t.step,
                        t.state,
                        t.action,
                        t.reward,
                        t.next_state,
                        t.done,
                    ]
                )


