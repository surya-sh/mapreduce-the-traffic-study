"""A route-choice network: how drivers react to predicted travel times.

Each trip group (say, uptown trips) picks among its own routes. Drivers split
across routes by a logit on the *predicted* times the deployed model shows them,
and the *realized* times follow from the resulting flows through the BPR latency
function. That loop, prediction -> route choice -> travel times, is what makes
the prediction performative.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Network:
    free_flow: np.ndarray  # minutes per route with no traffic
    capacity: np.ndarray  # vehicles per hour per route
    group: np.ndarray  # which trip group each route serves
    demand: np.ndarray  # vehicles per hour per group
    # How sharply drivers chase the fastest predicted route. Large values mean
    # strong feedback (the paper's rho past 1), where retraining can oscillate.
    sensitivity: float = 8.0

    def flows(self, shares: np.ndarray) -> np.ndarray:
        """Vehicles per hour on each route when each group splits by `shares`."""
        return self.demand[self.group] * shares

    def times(self, shares: np.ndarray) -> np.ndarray:
        """Realized minutes per route when each group splits by `shares`."""
        return self.free_flow * (1 + 0.15 * (self.flows(shares) / self.capacity) ** 4)

    def respond(self, predicted: np.ndarray) -> np.ndarray:
        """The share of each group's drivers who take each route, given predictions.

        A logit on predicted time relative to the group's mean, weighted by
        capacity: when every route is predicted equally fast drivers split as
        they do by `habit`, and a wide avenue draws more of them than a side
        street predicted just as fast.
        """
        shares = np.empty_like(predicted)
        for g in np.unique(self.group):
            mine = self.group == g
            p = predicted[mine]
            z = -self.sensitivity * (p - p.min()) / p.mean()
            e = self.capacity[mine] * np.exp(z)
            shares[mine] = e / e.sum()
        return shares

    def habit(self) -> np.ndarray:
        """Before any model is deployed, drivers split in proportion to capacity."""
        shares = np.empty_like(self.capacity)
        for g in np.unique(self.group):
            mine = self.group == g
            shares[mine] = self.capacity[mine] / self.capacity[mine].sum()
        return shares

    def congestion(self, shares: np.ndarray) -> np.ndarray:
        """Per-route level in [0, 1]: 0 at free flow, near 1 when badly jammed."""
        return 1 - self.free_flow / self.times(shares)
