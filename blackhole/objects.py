"""Manim mobjects for the warped-spacetime and lensing diagrams."""

from __future__ import annotations

import numpy as np
from manim import *

from .geodesics import B_CRIT, R_PHOTON, RS, ray_path
from .theme import BLUE, BLUE_PALE, FAINT, GOLD, GOLD_DEEP, INK, TEAL


# --------------------------------------------------------------------------
# Spacetime embedding diagram (Flamm paraboloid, shifted so the rim is flat)
# --------------------------------------------------------------------------

R_RIM = 10.0
Z_RIM = 2.0 * np.sqrt(RS * (R_RIM - RS))
SCALE = 0.50
ELEV = np.deg2rad(33.0)
AZIM = np.deg2rad(-34.0)
Y_OFFSET = 0.38


def _project(points, scale=SCALE):
    pts = np.asarray(points, dtype=float)
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    ca, sa = np.cos(AZIM), np.sin(AZIM)
    xr = ca * x - sa * y
    yr = sa * x + ca * y
    sx = xr * scale
    sy = (yr * np.sin(ELEV) + z * np.cos(ELEV)) * scale + Y_OFFSET
    return np.column_stack([sx, sy, np.zeros_like(sx)])


def _z_profile(r):
    return 2.0 * np.sqrt(RS * np.maximum(np.asarray(r) - RS, 0.0)) - Z_RIM


def _curve(points3d, color, width, opacity, smooth=False):
    m = VMobject()
    if smooth:
        m.set_points_smoothly(points3d)
    else:
        m.set_points_as_corners(points3d)
    m.set_stroke(color=color, width=width, opacity=opacity)
    m.set_fill(opacity=0)
    return m


def build_funnel(warp: float = 1.0):
    """Return the funnel grid at a given warp (0 = flat, 1 = fully bent)."""
    z_h = warp * _z_profile(RS)
    z_rim = 0.0

    r_rings = RS + (R_RIM - RS) * np.linspace(0.0, 1.0, 14)[1:] ** 1.35
    thetas = np.linspace(0.0, 2.0 * np.pi, 41)[:-1]

    curves = []

    # Radial grid lines.
    r_line = np.linspace(RS + 0.035, R_RIM, 130)
    z_line = z_rim + warp * _z_profile(r_line)
    for theta in thetas:
        pts = np.column_stack([
            r_line * np.cos(theta),
            r_line * np.sin(theta),
            z_line,
        ])
        op = 0.30 + 0.12 * (0.5 + 0.5 * np.sin(theta - 0.6))
        curves.append(_curve(_project(pts), BLUE, 1.35, op))

    # Concentric rings.
    ring_thetas = np.linspace(0.0, 2.0 * np.pi, 220)
    for r in r_rings:
        z = z_rim + warp * _z_profile(r)
        pts = np.column_stack([
            r * np.cos(ring_thetas),
            r * np.sin(ring_thetas),
            np.full_like(ring_thetas, z),
        ])
        op = 0.24 + 0.26 * (1.0 - (r - RS) / (R_RIM - RS)) ** 1.5
        curves.append(_curve(_project(pts), BLUE_PALE, 1.05, op, smooth=True))

    # The throat: opaque black disk plus a gold rim.
    horizon_theta = np.linspace(0.0, 2.0 * np.pi, 240)
    horizon_pts = np.column_stack([
        RS * np.cos(horizon_theta),
        RS * np.sin(horizon_theta),
        np.full_like(horizon_theta, z_h),
    ])
    disk_pts = _project(horizon_pts)

    glow_far = _curve(disk_pts, GOLD_DEEP, 30, 0.055, smooth=True)
    glow_mid = _curve(disk_pts, GOLD, 11, 0.13, smooth=True)
    glow_inner = _curve(disk_pts, GOLD, 3.2, 0.22, smooth=True)
    ring = _curve(disk_pts, GOLD, 2.1, 0.98, smooth=True)
    disk = Polygon(*disk_pts, fill_color=BLACK, fill_opacity=1.0, stroke_width=0)
    hole = VGroup(glow_far, glow_mid, glow_inner, disk, ring)

    group = VGroup(*curves, hole)
    anchor = _project([[RS * np.cos(-0.25), RS * np.sin(-0.25), z_h]])[0]
    center = _project([[0.0, 0.0, z_h]])[0]
    return group, anchor, center


def spacetime_grid_3d(horizon_radius=1.0, outer_radius=5.4):
    """Embed the exterior equatorial spatial slice, with its throat at z=0."""
    grid = VGroup()

    def point(t, theta):
        radius = horizon_radius + t * t
        return np.array([
            radius * np.cos(theta),
            radius * np.sin(theta),
            2.0 * np.sqrt(horizon_radius) * t,
        ])

    def add_curve(points, opacity):
        curve = VMobject(shade_in_3d=True)
        curve.set_points_as_corners(points)
        distance = np.linalg.norm([points[0], points[-1]], axis=1)
        fade = np.clip((distance / horizon_radius - 1.0) / 0.85, 0, 1)
        curve.set_stroke(BLUE_PALE, width=1.05, opacity=opacity * fade)
        curve.set_fill(opacity=0)
        grid.add(curve)

    t_max = np.sqrt(outer_radius - horizon_radius)
    intervals = np.linspace(0, t_max, 13)
    for theta in np.linspace(0, TAU, 32, endpoint=False):
        for start, end in zip(intervals[:-1], intervals[1:]):
            add_curve([point(t, theta) for t in np.linspace(start, end, 7)], 0.48)

    for t in np.linspace(0.16, t_max, 18):
        angles = np.linspace(0, TAU, 33)
        for start, end in zip(angles[:-1], angles[1:]):
            add_curve([point(t, theta) for theta in np.linspace(start, end, 7)], 0.40)

    return grid


# --------------------------------------------------------------------------
# Light rays in the equatorial plane
# --------------------------------------------------------------------------

RAY_SCALE = 0.55


def ray_vmobject(b, *, color=BLUE, width=1.7, opacity=0.55, flip=False,
                 dphi=2.2e-3, r_start=28.0):
    pts, captured = ray_path(b, dphi=dphi, r_start=r_start, r_stop=r_start)
    pts = np.asarray(pts, dtype=float)
    if flip:
        pts[:, 1] *= -1.0
    pts *= RAY_SCALE
    m = VMobject()
    m.set_points_as_corners(np.column_stack([pts, np.zeros(len(pts))]))
    m.set_stroke(color=color, width=width, opacity=opacity)
    m.set_fill(opacity=0)
    return m, captured


def horizon_mobject(radius=RS * RAY_SCALE):
    ring_theta = np.linspace(0.0, 2.0 * np.pi, 200)
    pts = np.column_stack([
        radius * np.cos(ring_theta),
        radius * np.sin(ring_theta),
        np.zeros_like(ring_theta),
    ])
    disk = Polygon(*pts, fill_color=BLACK, fill_opacity=1.0, stroke_width=0)
    glow = VMobject().set_points_smoothly(pts)
    glow.set_stroke(GOLD, width=16, opacity=0.055)
    rim = VMobject().set_points_smoothly(pts)
    rim.set_stroke(GOLD, width=1.8, opacity=0.95)
    return VGroup(glow, disk, rim)


def photon_sphere_mobject(radius=R_PHOTON * RAY_SCALE):
    circle = Circle(radius=radius, color=TEAL, stroke_width=1.2, stroke_opacity=0.55)
    dashed = DashedVMobject(circle, num_dashes=44, dashed_ratio=0.55)
    dashed.set_stroke(TEAL, width=1.15, opacity=0.55)
    return dashed
