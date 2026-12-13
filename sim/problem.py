"""The ETA model on a `Network` as a performative prediction problem.

In the notation of Perdomo et al. [PZMH20] and Farina & Perdomo:

- A model theta is one predicted time per route, in a box Theta = [lo, hi]:
  no faster than free flow, no slower than `slowest` times free flow (a crawl
  of about 1.5 mph on the calibrated network; slower trips count as that).
- Deploying theta makes drivers choose routes by it (`Network.respond`). The
  data z that comes back is the vector of mean minutes per route, measured from
  that period's trips and clipped to the same box (a route nobody took counts
  as free flow). That is the distribution map D(theta).
- The loss is the squared ETA error averaged over routes,
  l(z; theta) = |theta - z|^2 / (2 d).

So retraining is RRM(theta) = E[z] = `mean(theta)`, the gradient the paper's
methods use is (theta - z) / d, and the loss is 1/d-strongly convex and
1/d-smooth in z, which makes the paper's rho = L beta / gamma exactly the
Lipschitz constant L of `mean`: how much a change in predictions changes the
travel times it causes. `rho` measures it.

Everything here that takes expectations uses the simulator's exact response,
which no deployment method gets to see: they only get `sample`d trips.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import root

from sim.network import Network


@dataclass(frozen=True)
class Observation:
    """What one deployment's trips say: per route, how many and their mean minutes."""

    trips: np.ndarray
    minutes: np.ndarray  # NaN where a route had no trips


@dataclass(frozen=True)
class Problem:
    net: Network
    lo: np.ndarray
    hi: np.ndarray
    noise: float = 0.0  # log-normal sigma of one trip's minutes

    @classmethod
    def of(cls, net: Network, noise: float = 0.0, slowest: float = 8.0) -> "Problem":
        return cls(net, net.free_flow.copy(), slowest * net.free_flow, noise)

    @property
    def d(self) -> int:
        return len(self.lo)

    def clip(self, minutes: np.ndarray) -> np.ndarray:
        return np.clip(minutes, self.lo, self.hi)

    def start(self) -> np.ndarray:
        """The first model: fit to the traffic before any model was deployed."""
        return self.clip(self.net.times(self.net.habit()))

    def mean(self, theta: np.ndarray) -> np.ndarray:
        """E[z] under D(theta): the route times theta causes. Also RRM(theta)."""
        return self.clip(self.net.times(self.net.respond(theta)))

    def operator(self, theta: np.ndarray) -> np.ndarray:
        """S(theta) = E_{z ~ D(theta)} grad l(z; theta), the paper's EVI operator."""
        return (theta - self.mean(theta)) / self.d

    # What a deployment observes

    def sample(
        self, theta: np.ndarray, trips: int, rng: np.random.Generator
    ) -> Observation:
        """The statistics of `trips` trips logged while theta is deployed.

        The same numbers `jobs.route_times` computes from a trips file written
        by `sim.trips.write`, without the file.
        """
        shares = self.net.respond(theta)
        flow = self.net.flows(shares)
        counts = rng.multinomial(trips, flow / flow.sum())
        times = self.net.times(shares)
        minutes = np.full(self.d, np.nan)
        for r in np.flatnonzero(counts):
            minutes[r] = times[r] * _mean_noise(self.noise, int(counts[r]), rng)
        return Observation(counts, minutes)

    def estimate(self, seen: Observation) -> np.ndarray:
        """z from an observation: mean minutes in the box, free flow where unseen."""
        return self.clip(np.where(seen.trips > 0, seen.minutes, self.lo))

    # How stable a mixture is (exact, for evaluation only)

    def gap(
        self,
        weights: Sequence[float] | np.ndarray,
        models: Sequence[np.ndarray],
        means: Sequence[np.ndarray] | None = None,
    ) -> float:
        """Gap_PS of the mixture: its loss minus the best single model's, on its own data.

        Zero means stable. In minutes squared: gap g is an excess root-mean-square
        ETA error of about sqrt(2 g) minutes per route.
        """
        w, theta, t = self._mixture(weights, models, means)
        own = float(w @ np.sum((theta - t) ** 2, axis=1))
        best = self.clip(w @ t)
        return (own - float(w @ np.sum((best - t) ** 2, axis=1))) / (2 * self.d)

    def evi_gap(
        self,
        weights: Sequence[float] | np.ndarray,
        models: Sequence[np.ndarray],
        means: Sequence[np.ndarray] | None = None,
    ) -> float:
        """Gap_EVI of the mixture (the paper's Definition 2); at least `gap`."""
        w, theta, t = self._mixture(weights, models, means)
        grads = (theta - t) / self.d
        return game_value(self.lo, self.hi, w, theta, grads)

    def _mixture(
        self,
        weights: Sequence[float] | np.ndarray,
        models: Sequence[np.ndarray],
        means: Sequence[np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = np.asarray(models, dtype=float)
        t = (
            np.array([self.mean(m) for m in theta])
            if means is None
            else np.asarray(means, dtype=float)
        )
        return np.asarray(weights, dtype=float), theta, t

    # Feedback strength

    def stable_point(self, tolerance: float = 1e-9) -> np.ndarray:
        """A model with theta = mean(theta): damped iteration, then a root solve.

        One exists because `mean` is continuous from the box into itself. This
        needs the exact response, so it is for analysis, not a deployment method.
        """
        theta = self.start()
        damping, best = 1.0, np.inf
        for _ in range(5000):
            step = self.mean(theta) - theta
            size = float(np.abs(step).max())
            if size < tolerance:
                return theta
            if size > best:  # overshooting: slow down
                damping = max(damping / 2, 1e-4)
            best = min(best, size)
            theta = theta + damping * step
        solved = root(lambda t: t - self.mean(self.clip(t)), theta, tol=1e-13)
        polished = self.clip(solved.x)
        if (
            np.abs(self.mean(polished) - polished).max()
            < np.abs(self.mean(theta) - theta).max()
        ):
            theta = polished
        return theta

    def jacobian(self, theta: np.ndarray, h: float = 1e-5) -> np.ndarray:
        """d mean / d theta at theta, by central differences."""
        out = np.empty((self.d, self.d))
        for r in range(self.d):
            e = np.zeros(self.d)
            e[r] = h
            out[:, r] = (self.mean(theta + e) - self.mean(theta - e)) / (2 * h)
        return out

    def rho(self, theta: np.ndarray | None = None) -> float:
        """Feedback strength at theta (default: the stable point).

        The largest singular value of `mean`'s Jacobian: the local Lipschitz
        constant L, which is the paper's rho for this loss. Below 1, retraining
        contracts toward the stable point; above 1 it need not.
        """
        at = self.stable_point() if theta is None else theta
        return float(np.linalg.norm(self.jacobian(at), 2))


def game_value(
    lo: np.ndarray,
    hi: np.ndarray,
    weights: np.ndarray,
    models: np.ndarray,
    grads: np.ndarray,
) -> float:
    """max over theta' in the box of sum_i w_i <g_i, theta_i - theta'>."""
    pooled = weights @ grads
    worst = np.where(
        pooled > 0, lo, hi
    )  # the comparator that minimizes <pooled, theta'>
    return float(weights @ np.sum(grads * models, axis=1) - pooled @ worst)


def _mean_noise(sigma: float, n: int, rng: np.random.Generator) -> float:
    """The mean of n log-normal factors with mean 1 and log-sigma `sigma`."""
    if sigma == 0.0:
        return 1.0
    if n <= 256:
        return float(rng.lognormal(-(sigma**2) / 2, sigma, n).mean())
    # Central limit: cheaper than drawing a million trips, same first two moments.
    return float(rng.normal(1.0, np.sqrt(np.expm1(sigma**2) / n)))
