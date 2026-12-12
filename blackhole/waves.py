"""Equatorial slice of a massless scalar packet scattered by a Kerr black hole.

Units G = c = M = 1. See Brito, Cardoso & Pani, Superradiance, §4.7.1
(arXiv:1501.06570). Work with l = m = 1 and normalize S(pi/2) to one.
"""

from functools import lru_cache

import cv2
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import obl_cv

from blackhole.objects import grid_twist, spacetime_grid_3d
from blackhole.penrose import HORIZON, SPIN

OMEGA_H = SPIN / (2 * HORIZON)
RADII = np.linspace(HORIZON, 138, 2048)


def scattering_modes(omega, match_radius=420):
    """Return r times the regular radial modes and their two flux checks.

    Factor exp(-i chi) out of the Boyer-Lindquist radial function, where
    chi' = K / Delta. The remaining u is regular on the future horizon.
    Solve all the frequencies together, starting on the ingoing branch.
    """
    a, rp = SPIN, HORIZON
    rm = 2 - rp
    lam = obl_cv(1, 1, a * omega) + (a * omega) ** 2 - 2 * a * omega

    def rhs(r, state):
        u, du = state.reshape(2, -1)
        delta = (r - rp) * (r - rm)
        k = (r * r + a * a) * omega - a
        ddu = ((2j * omega * r + lam) * u - (2 * r - 2 - 2j * k) * du) / delta
        return np.concatenate((du, ddu))

    slope = (2j * omega * rp + lam) / (rp - rm - 2j * (2 * rp * omega - a))
    eps = 1e-6
    result = solve_ivp(
        rhs,
        (rp + eps, match_radius),
        np.r_[1 + eps * slope, slope],
        t_eval=np.r_[RADII[1:], match_radius],
        method="DOP853",
        rtol=2e-10,
        atol=1e-11,
    )
    if not result.success:
        raise RuntimeError(result.message)

    # Match u to the incident 1/r series and its outgoing conjugate
    # multiplied by exp(2 i chi). Only the modulus of the latter is needed.
    r = match_radius
    b = lam / (2j * omega)
    c = (2 - 2j * (a * a * omega - a) + (lam - 2) * b) / (4j * omega)
    f = (1 + b / r + c / r**2) / r
    df = -(1 + 2 * b / r + 3 * c / r**2) / r**2
    chi_prime = ((r * r + a * a) * omega - a) / ((r - rp) * (r - rm))
    dg = df.conj() + 2j * chi_prime * f.conj()
    u, du = result.y[:, -1].reshape(2, -1)
    incident = (u * dg - du * f.conj()) / (f * dg - df * f.conj())
    reflected = (u - incident * f) / f.conj()
    gain = abs(reflected / incident) ** 2 - 1
    horizon_flux = 2 * rp * (omega - OMEGA_H) / (omega * abs(incident) ** 2)

    # In ingoing Kerr-Schild time and azimuth the remaining phase is -omega*r.
    u = np.column_stack((np.ones_like(omega), result.y[: len(omega), :-1]))
    modes = RADII * u * np.exp(-1j * np.outer(omega, RADII)) / incident[:, None]
    return modes, gain, horizon_flux


@lru_cache(maxsize=1)
def packet_modes():
    """A narrow packet. Every frequency lies strictly below the spin threshold."""
    omega = np.linspace(0.18, 0.45, 61)
    modes, gain, flux = scattering_modes(omega)
    if np.max(abs(gain + flux)) > 1e-6 or not np.all(gain > 0):
        raise ArithmeticError("Inconsistent Kerr scattering fluxes")
    envelope = np.exp(-0.5 * ((omega - 0.335) / 0.042) ** 2)
    return omega, modes * (envelope / envelope.sum())[:, None]


def packet(time):
    """Complex equatorial r Phi without exp(i phi) at Kerr-Schild time t."""
    omega, modes = packet_modes()
    return np.einsum("i,ij->j", np.exp(-1j * omega * time), modes)


class WaveSurface:
    """Oblique height plot of r Re(Phi) through the horizon's equator.

    An orthographic view keeps near and far wavelengths on the same scale.
    The horizon is enlarged to keep it visible beside several wavelengths.
    """

    width = 13.6
    radius = 1.0
    wave_height = 0.19
    outer_radius = 6.58
    elevation = np.deg2rad(25)

    def __init__(self, pixels):
        self.pixels = pixels
        self.height = int(pixels * 6.2 / self.width)
        axis = np.linspace(-self.width / 2, self.width / 2, pixels, dtype=np.float32)
        x = axis[None, :]
        y = axis[:, None]
        rho = np.hypot(x, y)
        angle = np.arctan2(y, x)
        self.cos = np.cos(angle)
        self.sin = np.sin(angle)
        radial_index = (
            (rho - self.radius) * (len(RADII) - 1) / (self.outer_radius - self.radius)
        )
        self.radial_map = cv2.convertMaps(
            radial_index, np.zeros_like(rho), cv2.CV_16SC2
        )
        edge = np.clip((self.outer_radius - rho) / 0.62, 0, 1)
        self.field_mask = edge * np.clip((rho - self.radius + 0.12) / 0.12, 0, 1)
        self.columns = np.arange(pixels)
        self.output = np.arange(self.height)[:, None]
        self.spacing = self.width / (pixels - 1)
        self.center = (self.height - 1) / 2
        self.sin_el = np.sin(self.elevation)
        self.cos_el = np.cos(self.elevation)
        self.plane_height = y * self.sin_el
        self.map_x = np.broadcast_to(
            self.columns.astype(np.float32), (self.height, pixels)
        ).copy()

        screen_x = x
        screen_y = (self.center - self.output) * self.spacing
        screen_radius = np.hypot(screen_x, screen_y)
        shade = np.clip(1 - (screen_radius / 7.2) ** 4, 0, 1)
        shade *= np.clip(
            (self.center - abs(self.output - self.center)) * 10 / self.height, 0, 1
        )
        self.backdrop = (shade[..., None] * np.array([19, 26, 38])).astype(np.uint8)

        # Reuse Chapter 1's meridians and parallels below the wave plane.
        self.grid = spacetime_grid_3d(self.radius, 6.3, rim_z=-0.37)
        self.grid.stretch(0.30, 2, about_point=np.zeros(3))
        for curve in self.grid:
            curve.insert_n_curves(96 if curve.width + curve.height > 1 else 12)
        self.twist = grid_twist(self.grid, self.radius)
        self.inks = [
            tuple(curve.get_stroke_color().to_rgb() * curve.get_stroke_opacity() * 172)
            for curve in self.grid
        ]

        # The front of the sphere has negative depth relative to its center.
        chord = self.radius**2 - screen_radius**2
        self.horizon_depth = np.where(
            chord >= 0, -np.sqrt(np.maximum(chord, 0)), np.inf
        )

    def grid_frame(self, time):
        """Project the twisted funnel into the same view as the wave."""
        phase = (time + 122) / 236
        self.twist(2 * np.pi * (0.22 + 1.45 * phase), drift=2 * np.pi * 0.24 * phase)
        image = self.backdrop.copy()
        for curve, color in zip(self.grid, self.inks, strict=True):
            x, y, z = np.vstack((curve.get_start_anchors(), curve.get_end())).T
            points = np.column_stack(
                (
                    (self.pixels - 1) / 2 + x / self.spacing,
                    self.center - (y * self.sin_el + z * self.cos_el) / self.spacing,
                )
            )
            cv2.polylines(
                image,
                [np.rint(points * 16).astype(np.int32)],
                False,
                color,
                max(1, round(self.pixels / 960)),
                cv2.LINE_AA,
                shift=4,
            )
        image[np.isfinite(self.horizon_depth)] = 0
        return image

    def projection(self, displacement):
        """Map screen coordinates back to the foremost visible grid points."""
        projected = (
            self.center
            - (self.plane_height + self.cos_el * displacement) / self.spacing
        )
        # Rows run from the foreground to the background. Invert the
        # projected elevation along each ray, interpolating between samples.
        lookup = np.full((self.height, self.pixels), self.pixels - 1, dtype=np.int32)
        row = np.ceil(projected).astype(np.int32)
        visible = (row >= 0) & (row < self.height)
        y, x = np.nonzero(visible)
        np.minimum.at(lookup, (row[y, x], x), y)
        np.minimum.accumulate(lookup, axis=0, out=lookup)
        prev = np.maximum(lookup - 1, 0)
        hi = projected[prev, self.columns]
        lo = projected[lookup, self.columns]
        frac = np.clip((hi - self.output) / np.maximum(hi - lo, 1e-5), 0, 1)
        return (prev + frac).astype(np.float32)

    def frame(self, time):
        field = packet(time).astype(np.complex64)
        radial = cv2.remap(
            field.view(np.float32).reshape(1, -1, 2),
            *self.radial_map,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        amplitude = (
            radial[..., 0] * self.cos - radial[..., 1] * self.sin
        ) * self.field_mask
        displacement = self.wave_height * amplitude
        map_y = self.projection(displacement)

        def sample(data):
            return cv2.remap(data, self.map_x, map_y, cv2.INTER_LINEAR)

        value = sample(amplitude)
        y = (map_y - (self.pixels - 1) / 2) * self.spacing
        depth = y * self.cos_el - self.wave_height * value * self.sin_el
        dy, dx = np.gradient(displacement, self.spacing)
        dx, dy = sample(dx), sample(dy)
        light = (0.7 - 0.36 * dx + 0.6 * dy) / np.sqrt(1 + dx * dx + dy * dy)
        crest = np.clip(value, 0, 1)
        strength = np.clip(abs(value), 0, 1)
        illumination = 0.24 + 0.76 * np.maximum(0, light)
        level = (0.10 + 0.28 * strength + 0.47 * crest) * illumination
        level += 0.17 * crest**5
        # Cool incident crests, warm scattered crests. Color denotes the
        # phase of the demonstration, never an arbitrary amplification.
        mix = np.clip((time + 10) / 44, 0, 1)
        palette = np.array(
            [65 + 190 * mix, 211 - 46 * mix, 247 - 178 * mix], np.float32
        )
        base = np.array([16, 24, 36], np.float32)
        colors = level[..., None] * palette + base
        colors += (np.clip(crest - 0.59, 0, 0.41) ** 2 * 750)[..., None]
        rgba = np.empty((*level.shape, 4), dtype=np.uint8)
        visibility = np.clip(2.1 * strength, 0, 1)
        visibility[depth >= self.horizon_depth] = 0
        background = self.grid_frame(time)
        colors = colors * visibility[..., None] + background * (
            1 - visibility[..., None]
        )
        rgba[:, :, :3] = np.minimum(colors, 255)
        rgba[:, :, 3] = 255
        return rgba
