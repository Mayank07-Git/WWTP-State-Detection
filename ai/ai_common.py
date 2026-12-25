"""
ai_common.py

Two things that all AI scripts need:

  load_plant()   the clean minute table, with a frozen inflow-NH4 probe made empty
  Som            a small Self-Organizing Map (the professor's method, our baseline to beat)

You do not run this file yourself. The ai_*.py scripts import it.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data/processed")
FIGURES = Path("data/figures")
PROBE_FROZEN_MIN = 240      # the inflow-NH4 probe never keeps exactly one value for 4 hours: then it is stuck


def load_plant(first="2025-08-03", last="2026-03-31 23:59"):
    """The clean minute table for the months that have inflow data (August 2025 to March 2026)."""
    plant = pd.read_parquet(DATA / "plant_clean.parquet").loc[first:last].copy()
    probe = plant["inflow_nh4"]
    same = probe.diff().eq(0)                                    # True: unchanged since the minute before
    length = same.groupby((~same).cumsum()).transform("size")    # how long each flat stretch lasts
    plant["inflow_nh4"] = probe.mask((length >= PROBE_FROZEN_MIN) | (probe <= 0))
    return plant


class Som:
    """A Self-Organizing Map: size x size neurons on a grid. Similar inputs land on nearby neurons."""

    def __init__(self, size=9, rounds=40, seed=0):
        self.size, self.rounds, self.seed = size, rounds, seed

    def fit(self, x):
        rng = np.random.default_rng(self.seed)
        n = self.size ** 2
        grid = np.array([(i, j) for i in range(self.size) for j in range(self.size)], float)
        apart = ((grid[:, None] - grid[None]) ** 2).sum(-1)       # squared distance between neurons on the map
        self.weights = x[rng.choice(len(x), n)].copy()            # start: random training examples
        for r in range(self.rounds):
            radius = (self.size / 2) * (1.2 / self.size) ** (r / (self.rounds - 1))   # big at first, then small
            pull = np.exp(-apart / (2 * radius ** 2))             # neighbours learn together
            best = self.winner(x)
            total = np.zeros_like(self.weights)
            np.add.at(total, best, x)                             # sum of the inputs that each neuron won
            count = np.bincount(best, minlength=n)
            self.weights = (pull @ total) / (pull @ count)[:, None]
        return self

    def winner(self, x):
        """For each input: the number of the neuron that is most similar to it."""
        return (-2 * x @ self.weights.T + (self.weights ** 2).sum(1)).argmin(1)

    def distance(self, x):
        """How different each input is from its winner neuron (big = the map has never seen this)."""
        return ((x - self.weights[self.winner(x)]) ** 2).mean(1)
