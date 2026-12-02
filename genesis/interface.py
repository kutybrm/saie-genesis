"""Public experiment settings, instrument readings and measurement reduction."""

from dataclasses import dataclass
from math import cos, sin
from typing import Callable

Vector = tuple[float, float]
Pair = tuple[Vector, Vector]

SPAN = 0.02
VELOCITY_NOISE = 0.0008


@dataclass(frozen=True)
class Experiment:
    id: str
    radius: float
    angle: float
    charges: tuple[int, int]

    @property
    def axis(self) -> Vector:
        """Unit vector from particle 1 toward particle 2 at t = 0."""
        return cos(self.angle), sin(self.angle)


@dataclass(frozen=True)
class Snapshot:
    time: float
    positions: Pair
    velocities: Pair


@dataclass(frozen=True)
class Reading:
    experiment: Experiment
    before: Snapshot
    after: Snapshot

    @property
    def signal(self) -> float:
        """Estimate signed radial force on particle 1 per unit charge product."""
        axis = self.experiment.axis
        elapsed = self.after.time - self.before.time
        # Both unit masses contribute an independent estimate of the same force.
        radial_change = sum(
            direction * (self.after.velocities[0][i] - self.before.velocities[0][i]
                         - self.after.velocities[1][i] + self.before.velocities[1][i])
            for i, direction in enumerate(axis)
        )
        q1, q2 = self.experiment.charges
        return radial_change / (2 * elapsed * q1 * q2)


Measure = Callable[[Experiment], Reading]
SIGNAL_NOISE = VELOCITY_NOISE / (2 * SPAN)
