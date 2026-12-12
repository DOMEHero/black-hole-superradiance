"""Render the orbit scene with manim -qh --fps 30 blackhole/scenes.py BlackHoleOrbit."""

from __future__ import annotations

import numpy as np
from manim import *

from blackhole.geodesics import R_PHOTON, RS
from blackhole.objects import (
    RAY_SCALE,
    build_funnel,
    horizon_mobject,
    photon_sphere_mobject,
    ray_vmobject,
    spacetime_grid_3d,
)
from blackhole.sky import ensure_lensed_sky, shadow_radius_fraction
from blackhole.theme import (
    BLUE,
    BLUE_PALE,
    DIM,
    FAINT,
    GOLD,
    GOLD_DEEP,
    INK,
    MUTED,
    TEAL,
)


BG = "#000000"


def _panel(group, opacity=0.78):
    bg = BackgroundRectangle(
        group, fill_color=BLACK, fill_opacity=opacity, buff=0.12, stroke_width=0
    )
    return VGroup(bg, group)


class BlackHoleOrbit(ThreeDScene):
    def construct(self):
        self.camera.background_color = "#181B21"
        self.camera.should_apply_shading = False
        self.set_camera_orientation(
            phi=68 * DEGREES,
            theta=-60 * DEGREES,
            zoom=0.82,
            focal_distance=100,
            frame_center=OUT * 1.7,
        )

        axes = ThreeDAxes(
            x_range=[-6.3, 6.3, 1],
            y_range=[-6.3, 6.3, 1],
            z_range=[-1.8, 5.2, 1],
            x_length=12.6,
            y_length=12.6,
            z_length=7.0,
            axis_config={
                "color": "#9097A3",
                "stroke_width": 1.4,
                "include_ticks": False,
                "tip_width": 0.12,
                "tip_height": 0.16,
            },
        )
        axes.shift(-axes.c2p(0, 0, 0))
        axes.set_shade_in_3d(True)
        labels = VGroup(*[
            MathTex(name, font_size=28, color=DIM).move_to(axes.c2p(*position))
            for name, position in [
                ("x", (6.65, 0, 0)),
                ("y", (0, 6.65, 0)),
                ("z", (0, 0, 5.55)),
            ]
        ])

        grid = spacetime_grid_3d()
        black_hole = Sphere(
            center=ORIGIN,
            radius=1.0,
            resolution=(20, 32),
            fill_color=BLACK,
            fill_opacity=1,
            checkerboard_colors=[BLACK, BLACK],
            stroke_width=0,
        )
        shadow = VGroup(*[
            Circle(
                radius=radius * self.camera.get_zoom(),
                stroke_width=0,
                fill_color=BLACK,
                fill_opacity=0.045,
                shade_in_3d=True,
            )
            for radius in np.linspace(1.85, 1.0, 48)
        ])

        self.add(axes, grid, shadow, black_hole)
        self.add_fixed_orientation_mobjects(*shadow, *labels)
        self.begin_ambient_camera_rotation(rate=TAU / 48)
        self.wait(24)
        self.stop_ambient_camera_rotation()


class SchwarzschildBlackHole(MovingCameraScene):
    def construct(self):
        self.camera.background_color = BG

        self.next_section("title")
        self.act_title()

        self.next_section("curved_spacetime")
        self.act_curved_spacetime()

        self.next_section("light_bending")
        self.act_light_bending()

        self.next_section("cinematic")
        self.act_cinematic()

    # ------------------------------------------------------------------
    def act_title(self):
        title_top = Tex("The", font_size=44, color=FAINT)
        title_main = Tex("Schwarzschild Black Hole", font_size=62, color=INK)
        subtitle = Tex(
            "the geometry of a non-rotating mass",
            font_size=30,
            color=MUTED,
        )
        rule = Line(LEFT * 2.1, RIGHT * 2.1, color=BLUE, stroke_width=1.2)

        heading = VGroup(title_top, title_main, rule, subtitle).arrange(
            DOWN, buff=0.18, aligned_edge=ORIGIN
        )
        heading.move_to(UP * 1.75)

        metric = MathTex(
            r"ds^2 = -\left(1-\frac{r_s}{r}\right)c^2\,dt^2",
            r"+ \left(1-\frac{r_s}{r}\right)^{-1}dr^2 + r^2\,d\Omega^2",
            font_size=36,
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        metric.next_to(heading, DOWN, buff=1.05)
        metric[0].set_color(INK)
        metric[1].set_color(BLUE_PALE)

        schwarzschild_radius = MathTex(
            r"r_s = \frac{2GM}{c^2}", font_size=42, color=GOLD
        )
        schwarzschild_radius.next_to(metric, DOWN, buff=0.55)

        self.play(Write(title_top, run_time=0.7))
        self.play(Write(title_main, run_time=1.4))
        self.play(Create(rule), FadeIn(subtitle, shift=DOWN * 0.1), run_time=0.9)
        self.wait(0.5)
        self.play(Write(metric, run_time=2.0))
        self.play(FadeIn(schwarzschild_radius, shift=UP * 0.15), run_time=0.8)
        self.wait(2.2)

        group = VGroup(heading, metric, schwarzschild_radius)
        self.play(FadeOut(group, shift=UP * 0.25), run_time=1.1)

    # ------------------------------------------------------------------
    def act_curved_spacetime(self):
        flat, anchor_flat, center_flat = build_funnel(warp=0.0)
        warped, anchor_warp, center_warp = build_funnel(warp=1.0)

        grid_label = MathTex(
            r"z = 2\sqrt{r_s\,(r-r_s)}", font_size=30, color=TEAL
        )
        grid_caption = Tex("embedding of the spatial slice", font_size=24, color=FAINT)
        grid_note = VGroup(grid_label, grid_caption).arrange(
            DOWN, buff=0.1, aligned_edge=LEFT
        )
        grid_note.to_corner(UL, buff=0.45)

        self.play(FadeIn(flat, run_time=1.5))
        self.play(FadeIn(grid_note, shift=RIGHT * 0.15), run_time=0.7)

        # The mass itself: a small gold pulse at the centre.
        mass = Dot(center_flat, radius=0.045, color=GOLD)
        mass_label = MathTex("M", font_size=34, color=GOLD)
        mass_label.next_to(mass, RIGHT, buff=0.22)
        pulse = Circle(
            radius=0.12, color=GOLD, stroke_width=2.5, stroke_opacity=0.75
        ).move_to(center_flat)

        self.play(FadeIn(mass, scale=0.6), FadeIn(mass_label, shift=RIGHT * 0.1))
        self.play(
            Create(pulse),
            pulse.animate.scale(4.2).set_stroke(opacity=0),
            run_time=1.1,
            rate_func=smooth,
        )
        self.wait(0.3)

        # Space bends.
        self.play(FadeOut(mass), FadeOut(mass_label), FadeOut(pulse), run_time=0.4)
        self.play(Transform(flat, warped, run_time=3.0, rate_func=smooth))
        self.wait(0.4)

        # The event horizon at the bottom of the well.
        r_label = MathTex(r"r = r_s", font_size=34, color=GOLD)
        h_label = Tex("event horizon", font_size=28, color=FAINT)
        h_group = VGroup(r_label, h_label).arrange(
            DOWN, buff=0.08, aligned_edge=LEFT
        )
        h_group.next_to(anchor_warp, RIGHT, buff=0.7)
        leader = Line(
            anchor_warp,
            h_group.get_left() + RIGHT * 0.06,
            color=GOLD_DEEP,
            stroke_width=1.1,
            stroke_opacity=0.7,
        )
        target = Dot(anchor_warp, radius=0.028, color=GOLD)

        caption = Tex(
            "mass tells spacetime how to curve",
            font_size=29,
            color=DIM,
        )
        caption.to_corner(DL, buff=0.5)

        glow = VGroup(
            Circle(radius=0.45, color=GOLD, stroke_width=14, stroke_opacity=0.04),
            Circle(radius=0.35, color=GOLD, stroke_width=5, stroke_opacity=0.10),
        ).move_to(center_warp)

        self.play(FadeIn(glow, scale=0.85), run_time=1.0)
        self.play(
            FadeIn(h_group, shift=RIGHT * 0.15),
            Create(leader),
            FadeIn(target, scale=0.5),
            FadeIn(caption, shift=UP * 0.1),
            run_time=0.9,
        )
        self.wait(2.6)

        self.play(
            FadeOut(
                VGroup(flat, grid_note, h_group, leader, target, caption, glow),
                shift=DOWN * 0.2,
            ),
            run_time=1.2,
        )

    # ------------------------------------------------------------------
    def act_light_bending(self):
        horizon = horizon_mobject()
        photon = photon_sphere_mobject()

        # A symmetric family of rays, in units of the mass M.
        specs = [
            (7.2, False), (-7.2, True),
            (6.15, False), (-6.15, True),
            (5.35, False), (-5.35, True),
            (4.15, False), (-4.15, True),
        ]

        paths = []
        captured_flags = []
        for b, flip in specs:
            path, captured = ray_vmobject(b, flip=flip)
            paths.append(path)
            captured_flags.append(captured)

        rays = VGroup(*paths)
        rays.set_stroke(BLUE, width=1.7, opacity=0.46)

        r_h = RS * RAY_SCALE
        r_ph = R_PHOTON * RAY_SCALE

        h_label = VGroup(
            MathTex(r"r_s = 2GM/c^2", font_size=30, color=GOLD),
            Tex("event horizon", font_size=25, color=FAINT),
        ).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        h_label.move_to(RIGHT * 4.45 + DOWN * 1.55)
        h_panel = _panel(h_label)
        h_leader = Line(
            np.array([r_h * 0.72, -r_h * 0.70, 0.0]),
            h_panel.get_left() + RIGHT * 0.04,
            color=GOLD_DEEP,
            stroke_width=1.1,
            stroke_opacity=0.65,
        )

        p_label = VGroup(
            MathTex(r"r_{\rm ph} = 3GM/c^2", font_size=30, color=TEAL),
            Tex("photon sphere", font_size=25, color=FAINT),
        ).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        p_label.move_to(RIGHT * 4.55 + UP * 2.25)
        p_panel = _panel(p_label)
        p_leader = Line(
            np.array([r_ph * 0.70, r_ph * 0.71, 0.0]),
            p_panel.get_left() + RIGHT * 0.04,
            color=TEAL,
            stroke_width=1.1,
            stroke_opacity=0.55,
        )

        caption = Tex(
            "light rays bend; those inside the horizon are lost",
            font_size=28,
            color=DIM,
        )
        caption.to_corner(DL, buff=0.45)
        caption_panel = _panel(caption, opacity=0.68)

        self.play(
            FadeIn(horizon, scale=0.9),
            Create(photon),
            run_time=1.3,
        )
        self.play(
            LaggedStart(*[Create(p) for p in paths], lag_ratio=0.06, run_time=1.8),
            run_time=1.8,
        )
        self.play(
            FadeIn(h_panel, shift=RIGHT * 0.12),
            Create(h_leader),
            FadeIn(p_panel, shift=RIGHT * 0.12),
            Create(p_leader),
            FadeIn(caption_panel, shift=UP * 0.1),
            run_time=1.0,
        )

        # Photons travelling along the geodesics.
        pulses = VGroup()
        animations = []
        for path, captured in zip(paths, captured_flags):
            length = path.get_arc_length()
            travel = float(np.clip(length / 5.2, 2.2, 5.0))

            core = Dot(radius=0.045, color=INK)
            halo = Dot(radius=0.135, color=BLUE_PALE, fill_opacity=0.10, stroke_width=0)
            photon_pulse = VGroup(halo, core).move_to(path.get_start())
            pulses.add(photon_pulse)

            move = MoveAlongPath(photon_pulse, path, run_time=travel, rate_func=linear)
            fade = FadeOut(photon_pulse, run_time=0.45)
            animations.append(Succession(move, fade))

        self.add(pulses)
        self.play(*animations)
        self.wait(1.0)

        self.play(
            FadeOut(
                VGroup(horizon, photon, rays, h_panel, h_leader,
                       p_panel, p_leader, caption_panel),
                shift=DOWN * 0.25,
            ),
            run_time=1.5,
        )

    # ------------------------------------------------------------------
    def act_cinematic(self):
        sky_path = ensure_lensed_sky()
        img = ImageMobject(str(sky_path))
        img.scale_to_fit_height(config.frame_height * 1.01)
        img.move_to(ORIGIN)

        ring_r = shadow_radius_fraction() * (config.frame_height / 2.0)

        ring = Circle(
            radius=ring_r, color=GOLD, stroke_width=1.5, stroke_opacity=0.92
        )
        inner = Circle(
            radius=ring_r - 0.012, color=INK, stroke_width=0.8, stroke_opacity=0.22
        )
        glow_1 = Circle(
            radius=ring_r + 0.008, color=GOLD, stroke_width=6, stroke_opacity=0.16
        )
        glow_2 = Circle(
            radius=ring_r + 0.035, color=GOLD_DEEP, stroke_width=15, stroke_opacity=0.06
        )
        glow_3 = Circle(
            radius=ring_r + 0.20, color=GOLD_DEEP,
            stroke_width=30, stroke_opacity=0.025,
        )
        ring_group = VGroup(glow_3, glow_2, glow_1, inner, ring)

        credit = VGroup(
            Tex("Schwarzschild black hole", font_size=29, color=DIM),
            MathTex(r"r_s = \frac{2GM}{c^2}", font_size=31, color=GOLD),
            Tex("a non-rotating mass", font_size=24, color=MUTED),
        ).arrange(DOWN, buff=0.10, aligned_edge=LEFT)
        credit.to_corner(DL, buff=0.5)

        self.play(FadeIn(img, run_time=2.2))
        self.play(FadeIn(ring_group, scale=0.97), run_time=1.0)
        self.play(FadeIn(credit, shift=UP * 0.12), run_time=0.9)
        self.wait(0.8)

        self.camera.frame.save_state()
        self.play(
            self.camera.frame.animate.scale(0.93),
            run_time=7.0,
            rate_func=smooth,
        )
        self.wait(2.0)

        self.play(
            FadeOut(Group(img, ring_group, credit), run_time=1.4),
        )
        self.wait(0.2)
