"""Null geodesics for a Schwarzschild black hole.

Units: G = c = M = 1, so the horizon is at r = 2 and the photon sphere
is at r = 3.  A photon orbit obeys the Binet equation

    d^2u/dphi^2 + u = 3 M u^2,        u = 1/r

which is what both the lensing map and the drawn rays integrate.
"""

from __future__ import annotations

import numpy as np

M = 1.0
RS = 2.0 * M
R_PHOTON = 3.0 * M
B_CRIT = 3.0 * np.sqrt(3.0) * M  # critical impact parameter (shadow radius at infinity)


def _accel(u):
    return 3.0 * M * u * u - u


def lensing_angles(
    b,
    r_camera: float = 30.0,
    r_escape: float = 400.0,
    dphi: float = 1.5e-3,
    max_steps: int = 24000,
) -> np.ndarray:
    """Asymptotic sky angle for photons hitting a camera at r_camera.

    ``b`` is the impact parameter.  The returned angle is measured from the
    camera-BH axis; rays with b < b_crit return NaN (captured).  Rays that
    wind around the photon sphere return angles beyond pi, which is exactly
    the higher-order ring structure seen by the camera.
    """
    b = np.asarray(b, dtype=float)
    u = np.full_like(b, 1.0 / r_camera)
    disc = np.maximum(1.0 / (b * b) - u * u + 2.0 * M * u**3, 0.0)
    up = np.sqrt(disc)
    phi = np.zeros_like(b)
    theta = np.full_like(b, np.nan)
    active = np.ones(b.shape, dtype=bool)

    for _ in range(max_steps):
        if not np.any(active):
            break

        idx = np.flatnonzero(active)
        ua, upa = u[idx], up[idx]

        k1u, k1p = upa, _accel(ua)
        k2u, k2p = upa + 0.5 * dphi * k1p, _accel(ua + 0.5 * dphi * k1u)
        k3u, k3p = upa + 0.5 * dphi * k2p, _accel(ua + 0.5 * dphi * k2u)
        k4u, k4p = upa + dphi * k3p, _accel(ua + dphi * k3u)

        un = ua + dphi / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        upn = upa + dphi / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        phin = phi[idx] + dphi

        u[idx], up[idx], phi[idx] = un, upn, phin

        escaped = (upn < 0.0) & (un < 1.0 / r_escape)
        captured = un >= 1.0 / RS

        if np.any(escaped):
            sel = idx[escaped]
            theta[sel] = phi[sel] + np.arctan2(u[sel], -up[sel])
            active[sel] = False
        if np.any(captured):
            active[idx[captured]] = False

    return theta


def ray_path(
    b: float,
    *,
    r_start: float = 25.0,
    r_stop: float = 25.0,
    dphi: float = 2.0e-3,
    max_steps: int = 12000,
):
    """Drawable trajectory of a photon entering horizontally from the left.

    The ray starts at x = -sqrt(r_start^2 - b^2), y = b with velocity +x.
    Returns (N x 2 points, captured).  Captured paths terminate on the
    horizon; escaping paths are clipped at r_stop after passing the hole.
    """
    b = abs(float(b))
    if b <= 1e-6:
        raise ValueError("b must be positive; use a near-radial ray instead")

    x0 = -np.sqrt(max(r_start * r_start - b * b, 0.0))
    y0 = b
    r0 = np.hypot(x0, y0)
    u = 1.0 / r0
    up = u * abs(x0) / b  # du/ds with s = -phi
    phi = np.arctan2(y0, x0)

    xs = []
    ys = []
    captured = False

    for i in range(max_steps):
        r = 1.0 / u
        xs.append(r * np.cos(phi))
        ys.append(r * np.sin(phi))

        if i and u >= 1.0 / RS:
            captured = True
            xs.append(RS * np.cos(phi))
            ys.append(RS * np.sin(phi))
            break
        if i and up < 0.0 and r > r_stop:
            break

        k1u, k1p = up, _accel(u)
        k2u, k2p = up + 0.5 * dphi * k1p, _accel(u + 0.5 * dphi * k1u)
        k3u, k3p = up + 0.5 * dphi * k2p, _accel(u + 0.5 * dphi * k2u)
        k4u, k4p = up + dphi * k3p, _accel(u + dphi * k3u)

        u_new = u + dphi / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        up = up + dphi / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        u = max(u_new, 1e-8)
        phi -= dphi

    return np.column_stack([xs, ys]), captured
