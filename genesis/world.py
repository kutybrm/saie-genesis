"""Private simulator and instrument behind the measurement interface."""

from dataclasses import dataclass
from math import hypot
from random import Random

from .interface import SPAN, VELOCITY_NOISE, Experiment, Measure, Pair, Reading, Snapshot, Vector

_FAMILIES = ("softened_power", "quadratic_core", "shifted_power")
_SUBSTEPS = 4
_ZERO_VELOCITIES: Pair = ((0.0, 0.0), (0.0, 0.0))


@dataclass(frozen=True)
class HiddenLaw:
    family: str
    scale: float
    coupling: float = 2.4
    exponent: float = 2.7

    def magnitude(self, radius: float) -> float:
        x = radius / self.scale
        if self.family == "softened_power":
            return self.coupling / (1 + x**self.exponent)
        if self.family == "quadratic_core":
            return self.coupling / (1 + x*x)**(self.exponent / 2)
        if self.family == "shifted_power":
            return self.coupling / (1 + x)**self.exponent
        raise ValueError(f"Unknown force family: {self.family}")


def draw_law(seed: int) -> HiddenLaw:
    """Balance families across consecutive triples and draw a continuous core scale."""
    family = _FAMILIES[(seed - 1) % len(_FAMILIES)]
    scale = Random(f"{seed}:world-scale").uniform(0.75, 1.65)
    return HiddenLaw(family, scale)


def _force_on_first(positions: Pair, charge_product: int, law: HiddenLaw) -> Vector:
    dx = positions[1][0] - positions[0][0]
    dy = positions[1][1] - positions[0][1]
    radius = hypot(dx, dy)
    if radius == 0:
        raise ValueError("Force direction is undefined at coincident positions.")
    radial_force = -charge_product * law.magnitude(radius)
    return radial_force * dx / radius, radial_force * dy / radius


def _trajectory(positions: Pair, charge_product: int, time: float, law: HiddenLaw) -> Snapshot:
    """Velocity Verlet for two unit masses with equal and opposite forces."""
    velocities = _ZERO_VELOCITIES
    step = time / _SUBSTEPS
    force = _force_on_first(positions, charge_product, law)
    for _ in range(_SUBSTEPS):
        half_velocities = tuple(
            tuple(v + sign * 0.5 * step * f for v, f in zip(velocity, force))
            for sign, velocity in zip((1, -1), velocities)
        )
        positions = tuple(
            tuple(x + step * v for x, v in zip(position, velocity))
            for position, velocity in zip(positions, half_velocities)
        )
        force = _force_on_first(positions, charge_product, law)
        velocities = tuple(
            tuple(v + sign * 0.5 * step * f for v, f in zip(velocity, force))
            for sign, velocity in zip((1, -1), half_velocities)
        )
    return Snapshot(time, positions, velocities)


def instrument(seed: int, law: HiddenLaw) -> Measure:
    """Return the only operation needed by the researcher."""
    def measure(experiment: Experiment) -> Reading:
        q1, q2 = experiment.charges
        if not 0.55 <= experiment.radius <= 4.5 or q1 not in (-1, 1) or q2 not in (-1, 1):
            raise ValueError("The instrument accepts 0.55–4.5 radius and charges ±1.")
        rng = Random(f"{seed}:instrument:{experiment.id}")
        x, y = (experiment.radius * component / 2 for component in experiment.axis)
        positions = ((-x, -y), (x, y))
        readings = []
        for time in (-SPAN, SPAN):
            snapshot = _trajectory(positions, q1 * q2, time, law)
            velocities = tuple(
                tuple(v + rng.gauss(0, VELOCITY_NOISE) for v in velocity)
                for velocity in snapshot.velocities
            )
            readings.append(Snapshot(time, snapshot.positions, velocities))
        return Reading(experiment, *readings)

    return measure
