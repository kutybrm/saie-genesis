"""Fit force hypotheses and select experiments using only public readings."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp
from random import Random
from typing import Callable

from .interface import SIGNAL_NOISE, Experiment, Measure, Reading

# Each family has the same parameter grid and an unrestricted signed amplitude.
SHAPES = {
    "softened_power": lambda x, p: 1 / (1 + x**p),
    "quadratic_core": lambda x, p: (1 + x*x)**(-p / 2),
    "shifted_power": lambda x, p: (1 + x)**(-p),
}
EXPONENT_GRID = tuple(i / 8 for i in range(12, 37))
SCALE_GRID = tuple(i / 20 for i in range(11, 40))


@lru_cache(maxsize=100_000)
def feature(family: str, radius: float, shape: float, scale: float) -> float:
    # Cache only basis values at a radius, never observations or fitted parameters.
    return SHAPES[family](radius / scale, shape)


@dataclass(frozen=True)
class Hypothesis:
    family: str
    amplitude: float
    shape: float
    scale: float
    residual_sse: float

    def predict(self, radius: float) -> float:
        return self.amplitude * feature(self.family, radius, self.shape, self.scale)


GridFit = tuple[Hypothesis, float]
Picker = Callable[[list[Experiment], list[GridFit]], Experiment]


def fit(samples: list[tuple[float, float]]) -> list[GridFit]:
    """Return every grid fit, with the least-squares precision factor for amplitude."""
    # Identical sets of readings give identical fits regardless of selection order.
    samples = sorted(samples)
    fits = []
    for family in SHAPES:
        for shape in EXPONENT_GRID:
            for scale in SCALE_GRID:
                features = [feature(family, radius, shape, scale) for radius, _ in samples]
                precision = sum(value**2 for value in features)
                amplitude = sum(value * signal for value, (_, signal)
                                in zip(features, samples)) / precision
                sse = sum((amplitude * value - signal)**2 for value, (_, signal)
                          in zip(features, samples))
                fits.append((Hypothesis(family, amplitude, shape, scale, sse), precision))
    return sorted(fits, key=lambda entry: entry[0].residual_sse)


def best_per_family(fits: list[GridFit]) -> list[Hypothesis]:
    """Take each family's first fit from the list sorted by training error."""
    best = {}
    for hypothesis, _ in fits:
        best.setdefault(hypothesis.family, hypothesis)
    return list(best.values())


def disagreement_pick(
    pool: list[Experiment], fits: list[GridFit], *, decisions: dict | None = None,
) -> Experiment:
    """Maximize the largest pairwise gap among current family representatives."""
    models = best_per_family(fits)

    def predictions(radius: float) -> dict[str, float]:
        return {model.family: model.predict(radius) for model in models}

    def gap(experiment: Experiment) -> float:
        values = predictions(experiment.radius).values()
        return max(values) - min(values)

    chosen = max(pool, key=gap)
    if decisions is not None:
        decisions[chosen.id] = {
            "family_predictions": predictions(chosen.radius),
            "max_pairwise_gap": gap(chosen),
        }
    return chosen


def adaptive_pick(pool: list[Experiment], fits: list[GridFit]) -> Experiment:
    """Sample where hypotheses and plausible parameter values disagree most."""
    variance = SIGNAL_NOISE**2
    best_sse = fits[0][0].residual_sse
    weighted = []
    for hypothesis, precision in fits:
        weight = exp((best_sse - hypothesis.residual_sse) / (2 * variance))
        if weight >= 1e-10:
            weighted.append((hypothesis, variance / precision, weight))
    total_weight = sum(weight for _, _, weight in weighted)

    def score(experiment: Experiment) -> float:
        predictions = []
        for hypothesis, amplitude_variance, weight in weighted:
            value = feature(hypothesis.family, experiment.radius, hypothesis.shape, hypothesis.scale)
            predictions.append((value * hypothesis.amplitude, value**2 * amplitude_variance, weight))
        mean = sum(value * weight for value, _, weight in predictions) / total_weight
        return sum(weight * ((value - mean)**2 + uncertainty)
                   for value, uncertainty, weight in predictions) / total_weight

    return max(pool, key=score)


@dataclass(frozen=True)
class ResearchResult:
    hypothesis: Hypothesis
    alternatives: tuple[Hypothesis, ...]
    readings: tuple[Reading, ...]


def investigate(
    measure: Measure,
    anchors: tuple[Experiment, ...],
    candidates: tuple[Experiment, ...],
    extra_budget: int,
    choose: Picker,
) -> ResearchResult:
    readings = [measure(experiment) for experiment in anchors]
    remaining = list(candidates)
    for _ in range(extra_budget):
        fits = fit([(reading.experiment.radius, reading.signal) for reading in readings])
        chosen = choose(remaining, fits)
        readings.append(measure(chosen))
        remaining.remove(chosen)
    fits = fit([(reading.experiment.radius, reading.signal) for reading in readings])
    best, *alternatives = best_per_family(fits)
    return ResearchResult(best, tuple(alternatives), tuple(readings))


def random_picker(seed: int) -> Picker:
    rng = Random(f"{seed}:baseline")

    def pick(pool: list[Experiment], _fits: list[GridFit]) -> Experiment:
        return rng.choice(pool)

    return pick
