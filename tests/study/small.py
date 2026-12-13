"""A seven-route network small enough to check the methods by hand."""

import numpy as np

from sim.network import Network
from sim.problem import Problem


def problem(sensitivity: float, load: float = 1.2, noise: float = 0.0) -> Problem:
    capacity = np.array([1000.0, 800, 600, 500, 500, 400, 300])
    group = np.array([0, 0, 0, 1, 1, 1, 1])
    demand = load * np.array([capacity[group == g].sum() for g in (0, 1)])
    free_flow = np.array([5.0, 6, 7, 8, 8, 9, 10])
    return Problem.of(Network(free_flow, capacity, group, demand, sensitivity), noise)
