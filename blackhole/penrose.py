"""An equatorial two-body decay in Kerr spacetime, G = c = M = 1.

Energies are in units of the incoming test particle's rest energy. The
parent comes from rest at infinity and decays at its radial turning point.
All three four-momenta have zero radial component there. Each worldline
uses the same horizon-penetrating Kerr–Schild time and azimuth.
"""

from dataclasses import dataclass

import numpy as np

SPIN = 0.995
HORIZON = 1 + np.sqrt(1 - SPIN**2)
SPLIT_RADIUS = 1.73
GAIN = 0.03


@dataclass(frozen=True)
class Trajectory:
    energy: float
    angular_momentum: float
    time: np.ndarray
    points: np.ndarray

    def position(self, t):
        return np.array([np.interp(t, self.time, xyz) for xyz in self.points.T])


def _trajectory(energy, mass_squared, end_radius, *, outgoing=False):
    """Integrate the separated first integrals from the split to one endpoint."""
    a, r0 = SPIN, SPLIT_RADIUS
    delta0 = r0**2 - 2 * r0 + a**2
    # The future-directed root of the radial potential R(r0) = 0.
    angular_momentum = (
        2 * a * energy
        - np.sqrt(delta0 * (energy**2 * r0**2 + mass_squared * r0 * (2 - r0)))
    ) / (2 - r0)
    x = angular_momentum - a * energy

    # Midpoints of a quadratic radial mesh remove the turning-point singularity.
    u = np.linspace(0, 1, 2049)
    radii = r0 + (end_radius - r0) * u**2
    r = r0 + (end_radius - r0) * ((u[1:] + u[:-1]) / 2) ** 2
    delta = r**2 - 2 * r + a**2
    p = r**2 * energy - a * x
    q = mass_squared * r**2 + x**2
    speed = np.sqrt(p**2 - delta * q)
    dr = speed if outgoing else -speed
    # Rationalize (P - sqrt(R))/Delta on the ingoing branch at the horizon.
    radial = (p + speed) / delta if outgoing else q / (p + speed)
    step = np.diff(radii) / dr
    time = np.r_[0, np.cumsum(((r**2 + a**2) * radial + a * x - dr) * step)]
    azimuth = np.r_[0, np.cumsum((x + a * radial) * step)]
    # Use Kerr–Schild azimuth with the same radial scale as the Chapter 01 shell.
    angle = np.pi / 2 + 0.18 + azimuth + np.arctan(a / radii) - np.arctan(a / r0)
    points = np.column_stack(
        (radii * np.cos(angle), radii * np.sin(angle), np.zeros_like(u))
    )
    if time[-1] < 0:
        time, points = time[::-1], points[::-1]
    return Trajectory(energy, angular_momentum, time, points)


def penrose_decay():
    """Return the parent, captured and escaping timelike geodesic segments."""
    # Equal-mass daughters emitted in opposite directions in the parent frame:
    # E_out - E_captured = sqrt(2/r0) sqrt(1 - 4 m_daughter²).
    mass_squared = (1 - (1 + 2 * GAIN) ** 2 * SPLIT_RADIUS / 2) / 4
    if mass_squared <= 0:
        raise ValueError("Requested gain exceeds the massive two-body decay limit")
    return (
        _trajectory(1, 1, 5.15),
        _trajectory(-GAIN, mass_squared, 0.71),
        _trajectory(1 + GAIN, mass_squared, 5.15, outgoing=True),
    )
