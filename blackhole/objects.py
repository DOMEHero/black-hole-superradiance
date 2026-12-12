"""Manim mobjects for the warped-spacetime and lensing diagrams."""

from __future__ import annotations

import itertools

import numpy as np
from manim import (
    BLACK,
    DEGREES,
    LEFT,
    ORIGIN,
    OUT,
    RIGHT,
    TAU,
    UP,
    Arc,
    Circle,
    DashedVMobject,
    Line,
    MathTex,
    ThreeDAxes,
    UpdateFromAlphaFunc,
    VGroup,
    VMobject,
    linear,
    smooth,
)

from .creatures import PsiCreature
from .geodesics import R_PHOTON, RS, ray_path
from .theme import BLUE, BLUE_PALE, DIM, TEAL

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


def build_funnel(warp: float = 1.0):
    """Use the same spatial grid for the projected 2D diagram, flat to fully warped."""
    rim_z = -0.32
    grid = spacetime_grid_3d(RS, R_RIM, rim_z).shift(-rim_z * OUT)
    grid.set_shade_in_3d(False)
    for curve in grid:
        curve.points[:, 2] *= warp
        curve.set_points(_project(curve.points))

    z = -warp * Z_RIM
    anchor = _project([[RS * np.cos(-0.25), RS * np.sin(-0.25), z]])[0]
    center = _project([[0.0, 0.0, z]])[0]
    disk = horizon_mobject(RS * SCALE).stretch(np.sin(ELEV), 1).move_to(center)
    return grid.add(disk), anchor, center


def spacetime_grid_3d(horizon_radius=1.0, outer_radius=5.5, rim_z=-0.32):
    """Flamm paraboloid entirely below the x-y plane, open at the throat."""
    if not 0 < horizon_radius < outer_radius or rim_z >= 0:
        raise ValueError("Expected 0 < horizon_radius < outer_radius and rim_z < 0")

    # r = r_s + (R - r_s) u². In this parameter z is linear and each
    # meridian is exactly one quadratic Bézier, including the vertical tangent.
    depth = 2 * np.sqrt(horizon_radius * (outer_radius - horizon_radius))
    bottom = (rim_z - depth) * OUT
    rim = rim_z * OUT
    grid = VGroup()
    for i, angle in enumerate(np.linspace(0, TAU, 36, endpoint=False)):
        direction = np.cos(angle) * RIGHT + np.sin(angle) * UP
        base = horizon_radius * direction
        meridian = VMobject(shade_in_3d=True)
        meridian.start_new_path(base + bottom)
        meridian.add_quadratic_bezier_curve_to(
            base + (bottom + rim) / 2, outer_radius * direction + rim
        )
        major = i % 3 == 0
        color = BLUE_PALE if major else BLUE
        weight, opacity = (1.75, 0.71) if major else (1.3, 0.56)
        # Fade the open ends without drawing an extra rim at the horizon.
        levels = (0.0, 0.05, 0.10, 0.15, 0.2, 1.0)
        for start, end in itertools.pairwise(levels):
            section = meridian.get_subcurve(start, end)
            section.set_stroke(
                color, width=weight, opacity=opacity * (0.1 + 4.5 * start)
            )
            grid.add(section)

    for u in np.linspace(0.08, 1, 15):
        radius = horizon_radius + (outer_radius - horizon_radius) * u**2
        ring = Circle(radius=radius, shade_in_3d=True).shift(bottom + u * depth * OUT)
        ring.set_stroke(
            TEAL if u < 1 else BLUE_PALE, width=1.55, opacity=0.15 + 0.56 * u
        )
        grid.add(ring)
    return grid


def grid_twist(grid, horizon_radius, center_x=0):
    """Illustrate frame dragging by shearing the Schwarzschild embedding.

    The inverse-cube profile is a qualitative spin cue, not a Kerr embedding.
    Rotate from rest positions each frame so the twist is independent of fps.
    """
    meridians = []
    for curve in grid:
        if isinstance(curve, Circle):
            # A concentric parallel maps onto itself.
            continue
        curve.insert_n_curves(31 if np.ptp(curve.points[:, 2]) > 0.5 else 3)
        x, y = curve.points[:, :2].T
        rest = x - center_x + 1j * y
        weight = (horizon_radius / np.abs(rest)) ** 3
        meridians.append((curve, rest, weight))

    def twist(angle, drift=0):
        for curve, rest, weight in meridians:
            rotated = rest * np.exp(1j * (angle * weight + drift))
            curve.points[:, 0] = rotated.real + center_x
            curve.points[:, 1] = rotated.imag

    return twist


def frame_dragging(grid, horizon_radius):
    twist = grid_twist(grid, horizon_radius)

    def spin(_, t):
        # Accelerate briefly, then maintain speed. Share the motion between
        # drift and shear so the throat stays legible through two turns.
        ramp = 0.32
        phase = t**2 / (2 * ramp) if t < ramp else t - ramp / 2
        turn = TAU * phase / (1 - ramp / 2)
        twist(1.5 * turn, drift=0.62 * turn)

    return UpdateFromAlphaFunc(grid, spin, rate_func=linear)


def spin_arrow(radius, camera_theta):
    """Sweep the near side of the equatorial plane, in front of the sphere."""
    arrow = Arc(
        radius=1.65 * radius,
        start_angle=camera_theta - 105 * DEGREES,
        angle=86 * DEGREES,
        color=BLUE_PALE,
        stroke_width=4,
    ).add_tip(tip_length=0.3, tip_width=0.43)
    initial = arrow.copy()

    def sweep(mob, alpha):
        alpha = np.clip((alpha - 0.04) / 0.42, 0, 1)
        mob.become(initial).rotate(96 * DEGREES * alpha**2, about_point=np.zeros(3))
        opacity = smooth(min(alpha / 0.22, 1)) * smooth(min((1 - alpha) / 0.2, 1))
        mob.set_stroke(opacity=opacity)
        mob.tip.set_fill(opacity=opacity)

    return UpdateFromAlphaFunc(arrow, sweep, rate_func=linear, remover=True)


def black_hole_sphere(radius):
    """An unlit, camera-facing silhouette with no rim or specular highlights."""
    return Circle(radius=radius, color=BLACK, fill_opacity=1, stroke_width=0)


class OrbitingPsi(VGroup):
    """A camera-facing Psi with short strokes trailing its motion."""

    def __init__(self, height=0.94):
        self.actor = PsiCreature().curious(2 * RIGHT + UP)
        self.actor.scale_to_fit_height(0.94).center()
        self.accents = VGroup()
        for i in (-1, 0, 1):
            start = 0.51 * LEFT + (i * 0.105) * UP
            end = start + (0.32 - abs(i) * 0.13) * LEFT
            self.accents.add(Line(start, end, color=BLUE_PALE, stroke_width=2.4))
        super().__init__(self.actor, self.accents)
        self.scale(height / self.actor.height, about_point=ORIGIN)
        self.rest = [
            (part, part.points.copy()) for part in self.family_members_with_points()
        ]

    def pose(self, position, lean, tilt=0):
        for part, points in self.rest:
            part.set_points(points)
        self.rotate(lean, about_point=np.zeros(3))
        if tilt:
            self.rotate(tilt, axis=RIGHT, about_point=np.zeros(3))
        self.shift(position)


# The camera looks along +y and down onto the equator. Both split views
# and the final ergosphere use the same orthographic projection.
VIEW_TILT = 65 * DEGREES


class KerrView(VGroup):
    """A spinning 3D funnel with a camera-facing observer in the equatorial plane."""

    def __init__(self, x=0, *, stationary=False, large=False):
        self.center_x = x
        self.radius = radius = 1.18 if large else 0.76
        outer = 5.7 if large else 3.12
        self.orbit_radius = radius * (1.38 if large else 1.96)
        grid = spacetime_grid_3d(radius, outer, rim_z=-0.3).shift(x * RIGHT)
        if large:
            grid.stretch(0.81, 2, about_point=np.zeros(3))
            for curve in grid:
                curve.set_stroke(opacity=curve.get_stroke_opacity() * 0.55)
        self.twist = grid_twist(grid, radius, x)
        axes = (
            VGroup(
                Line(-outer * RIGHT, outer * RIGHT),
                Line(-outer * UP, outer * UP),
                Line(-3 * radius * OUT, 2.15 * radius * OUT),
            )
            .set_stroke(DIM, width=1.2, opacity=0.58)
            .set_shade_in_3d(True)
            .shift(x * RIGHT)
        )
        hole = black_hole_sphere(radius).rotate(VIEW_TILT, axis=RIGHT).shift(x * RIGHT)
        super().__init__(grid, axes, hole)
        # Keep the whole figure and its motion marks between the horizon
        # and static limit even when the projected orbit turns edge-on.
        self.traveler = None if stationary else OrbitingPsi(0.72 if large else 0.94)
        if stationary:
            observer = PsiCreature().scale_to_fit_height(0.94).look_at(3 * LEFT)
            observer.rotate(VIEW_TILT, axis=RIGHT)
            self.add(observer.move_to(x * RIGHT + self.orbit_radius * RIGHT))
        else:
            self.add(self.traveler)
        self.pose(0)

    def pose(self, t):
        self.twist(TAU * (0.25 + 0.72 * t), drift=TAU * 0.22 * t)
        if self.traveler is None:
            return
        angle = 1.82 * TAU * t
        # Follow the projected tangent as the orbit turns away from us.
        lean = np.arctan2(np.cos(VIEW_TILT) * np.sin(angle), np.cos(angle))
        position = self.center_x * RIGHT + self.orbit_radius * (
            RIGHT * np.sin(angle) - UP * np.cos(angle)
        )
        self.traveler.pose(position, lean, VIEW_TILT)
        # Only the near half of the orbit can pass in front of the silhouette.
        self.traveler.set_z_index(1 if position[1] < 0 else -1)


def static_limit_profile(horizon_radius, spin, theta):
    """Cylindrical radius and height of the static limit in the radial plot."""
    scale = horizon_radius / (1 + np.sqrt(1 - spin**2))
    radius = scale * (1 + np.sqrt(1 - spin**2 * np.cos(theta) ** 2))
    return radius * np.sin(theta), radius * np.cos(theta)


def ergosphere_surface(horizon_radius, spin=0.99):
    """Outer static limit in a spherical plot of Boyer–Lindquist r, with M=1."""

    def point(theta, phi):
        rho, z = static_limit_profile(horizon_radius, spin, theta)
        return rho * (np.cos(phi) * RIGHT + np.sin(phi) * UP) + z * OUT

    shell = VGroup()
    angles = np.linspace(0, np.pi, 49)
    for phi in np.linspace(0, TAU, 24, endpoint=False):
        meridian = [point(t, phi) for t in angles]
        # Translucent gores keep the underlying grid visible through the shell.
        opposite = [point(t, phi + TAU / 24) for t in reversed(angles)]
        shell.add(
            VMobject()
            .set_points_as_corners(meridian + opposite)
            .set_fill(TEAL, opacity=0.14)
            .set_stroke(width=0)
        )
        shell.add(
            VMobject()
            .set_points_smoothly(meridian)
            .set_stroke(TEAL, width=1.25, opacity=0.53 if np.sin(phi) < 0 else 0.18)
        )
    for theta in angles[4:-1:4]:
        x, _, z = point(theta, 0)
        equator = np.isclose(z, 0)
        shell.add(
            Circle(
                radius=x,
                color=TEAL,
                stroke_width=2.6 if equator else 1.1,
                stroke_opacity=0.95 if equator else 0.42,
            ).shift(z * OUT)
        )
    return shell.set_z_index(-2)


class TransparentErgosphere(VGroup):
    """Composite a thin front surface over the equatorial actors and horizon."""

    def __init__(self, horizon_radius, spin, tilt, *, meridian_count=14):
        self.far_fill = VMobject(fill_color=TEAL, fill_opacity=0.12, stroke_width=0)
        self.near_fill = VMobject(
            fill_color="#126663", fill_opacity=0.25, stroke_width=0
        )
        self.far_mesh = VMobject(
            stroke_color=TEAL, stroke_opacity=0.13, stroke_width=1.0
        )
        self.near_mesh = VMobject(
            stroke_color="#83DFCF", stroke_opacity=0.53, stroke_width=1.65
        )
        super().__init__(
            VGroup(self.far_fill, self.far_mesh).set_z_index(-2),
            VGroup(self.near_fill, self.near_mesh).set_z_index(2),
        )

        self.rho, self.z = static_limit_profile(
            horizon_radius, spin, np.linspace(0.001, np.pi - 0.001, 241)[:, None]
        )
        angles = np.linspace(0, TAU, 181)
        self.screen_angles = angles
        polar = np.linspace(0, np.pi, 121)
        parallels = [
            np.broadcast_arrays(theta * DEGREES, angles)
            for theta in (25, 40, 54, 65, 78, 102, 115, 126, 140, 155)
        ]
        meridians = [
            np.broadcast_arrays(polar, phi)
            for phi in np.linspace(0, TAU, meridian_count, endpoint=False)
        ]
        self.mesh = []
        for theta, phi in parallels + meridians:
            rho, z = static_limit_profile(horizon_radius, spin, theta)
            drho, dz = np.array(
                static_limit_profile(horizon_radius, spin, theta + 1e-5)
            ) - np.array(static_limit_profile(horizon_radius, spin, theta - 1e-5))
            xy = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
            points = rho[:, None] * xy + z[:, None] * OUT
            normals = -dz[:, None] * xy + drho[:, None] * OUT
            self.mesh.append((points, normals))
        self.orient(tilt)

    def orient(self, tilt):
        sine, cosine = np.sin(tilt), np.cos(tilt)
        screen_up = cosine * UP + sine * OUT
        self.toward_camera = -sine * UP + cosine * OUT
        x, y = np.cos(self.screen_angles), np.sin(self.screen_angles)
        # Each latitude projects to an ellipse. Intersect it with screen
        # rays and retain the outermost intersection for a smooth silhouette.
        vertical = y / cosine
        center = self.z * sine / cosine
        a = x**2 + vertical**2
        b = vertical * center
        discriminant = b**2 + a * (self.rho**2 - center**2)
        intersections = (b + np.sqrt(np.maximum(discriminant, 0))) / a
        radius = np.max(np.where(discriminant >= 0, intersections, 0), axis=0)
        border = radius[:, None] * (x[:, None] * RIGHT + y[:, None] * screen_up)
        for fill in (self.far_fill, self.near_fill):
            fill.set_points_smoothly(border)
        self.turn(0)

    def turn(self, angle):
        """Move the foreground meridians across the actors while the shell turns."""
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        self.far_mesh.clear_points()
        self.near_mesh.clear_points()
        for points, normals in self.mesh:
            points = points @ rotation
            facing = normals @ rotation @ self.toward_camera > 0
            cuts = np.flatnonzero(facing[1:] != facing[:-1]) + 1
            for start, end in itertools.pairwise([0, *cuts, len(points)]):
                layer = self.near_mesh if facing[start] else self.far_mesh
                layer.start_new_path(points[start])
                layer.add_points_as_corners(points[start + 1 : end + 1])


class LayeredErgosphere(TransparentErgosphere):
    """The original shell with a translucent surface in front of its contents."""

    def __init__(self, horizon_radius, tilt):
        spin = 0.99
        super().__init__(horizon_radius, spin, tilt)
        self.near_fill.set_fill(opacity=0.10)
        self.near_mesh.set_stroke(opacity=0.35, width=1.25)
        self.submobjects = [ergosphere_surface(horizon_radius, spin), self[1]]


class ParticleTrack(VGroup):
    """Move a Psi along a sampled worldline and draw only the path it has taken."""

    def __init__(self, path, color, height, look, *, tilt):
        self.path = path
        self.screen_up = np.cos(tilt) * UP + np.sin(tilt) * OUT
        self.actor = PsiCreature().curious(look).scale_to_fit_height(height)
        self.actor.rotate(tilt, axis=RIGHT)
        for part in (self.actor.stem, self.actor.left_arm, self.actor.right_arm):
            part.set_fill(color)
        # Keep both trails below both faces as the fragments separate.
        self.trail = VGroup(
            *(
                Line(
                    ORIGIN,
                    0.001 * RIGHT,
                    color=color,
                    stroke_width=3,
                    stroke_opacity=0.88 * (index / 31) ** 1.6,
                )
                for index in range(32)
            )
        ).set_z_index(-1)
        super().__init__(self.trail, self.actor)
        self.advance(path.time[0])

    def advance(self, t):
        point = self.path.position(t)
        self.actor.move_to(point)
        # Sample a finite interval of coordinate time, fading toward its tail.
        times = np.linspace(max(self.path.time[0], t - 4.5), t, len(self.trail) + 1)
        points = np.column_stack(
            [np.interp(times, self.path.time, axis) for axis in self.path.points.T]
        )
        for segment, start, end in zip(
            self.trail, points[:-1], points[1:], strict=True
        ):
            segment.set_points_as_corners((start, end))

    def travel(self, start, end, *, height=None):
        # Manim measures height along world y. Compensate for the billboard
        # tilt so the apparent height still matches the requested size.
        projection = self.screen_up[1]
        initial_height = self.actor.height / projection

        def update(track, alpha):
            time = start + (end - start) * alpha
            if height is not None:
                # Keep the fragment legible as the camera pulls back.
                track.actor.scale_to_fit_height(
                    (initial_height + (height - initial_height) * smooth(alpha))
                    * projection
                )
            track.advance(time)
            ahead = track.path.position(time + 0.1)
            tangent = ahead - track.path.position(time - 0.1)
            tangent = (
                tangent[0] * RIGHT + np.dot(tangent, self.screen_up) * self.screen_up
            )
            track.actor.look_at(
                track.actor.get_center() + 3 * tangent / np.linalg.norm(tangent)
            )

        return UpdateFromAlphaFunc(self, update, rate_func=linear)


def coordinate_frame():
    axes = ThreeDAxes(
        x_range=(-6.4, 6.4, 1),
        y_range=(-6.4, 6.4, 1),
        z_range=(-5.0, 2.1, 1),
        x_length=12.8,
        y_length=12.8,
        z_length=7.1,
        axis_config={
            "color": "#A9B2BF",
            "stroke_width": 1.35,
            "include_ticks": False,
            "tip_width": 0.11,
            "tip_height": 0.15,
        },
    )
    axes.shift(-axes.c2p(0, 0, 0))
    axes.set_shade_in_3d(True)
    labels = VGroup(
        MathTex("x", font_size=32, color=DIM).move_to(6.88 * RIGHT - 0.12 * OUT),
        MathTex("y", font_size=32, color=DIM).move_to(6.78 * UP),
        MathTex("z", font_size=32, color=DIM).move_to(2.35 * OUT),
    )
    return axes, labels


# --------------------------------------------------------------------------
# Light rays in the equatorial plane
# --------------------------------------------------------------------------

RAY_SCALE = 0.55


def ray_vmobject(
    b, *, color=BLUE, width=1.7, opacity=0.55, flip=False, dphi=2.2e-3, r_start=28.0
):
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
    return VGroup(
        Circle(radius=radius, fill_color=BLACK, fill_opacity=1, stroke_width=0)
    )


def photon_sphere_mobject(radius=R_PHOTON * RAY_SCALE):
    circle = Circle(radius=radius, color=TEAL, stroke_width=1.2, stroke_opacity=0.55)
    dashed = DashedVMobject(circle, num_dashes=44, dashed_ratio=0.55)
    dashed.set_stroke(TEAL, width=1.15, opacity=0.55)
    return dashed
