"""Preview with manim -pql --fps 30 blackhole/scenes.py <SceneName>."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from manim import (
    BLACK,
    DEGREES,
    DL,
    DOWN,
    IN,
    LEFT,
    ORIGIN,
    RIGHT,
    TAU,
    UP,
    Circle,
    Create,
    FadeIn,
    FadeOut,
    Group,
    ImageMobject,
    LaggedStart,
    Line,
    ManimColor,
    MathTex,
    Rectangle,
    ReplacementTransform,
    Scene,
    Tex,
    ThreeDScene,
    Transform,
    TransformFromCopy,
    UpdateFromAlphaFunc,
    VGroup,
    Write,
    interpolate_color,
    linear,
    smooth,
    squish_rate_func,
)

from blackhole.creatures import PsiCreature, question_bubble, side_speech_outline
from blackhole.objects import (
    VIEW_TILT,
    KerrView,
    LayeredErgosphere,
    ParticleTrack,
    TransparentErgosphere,
    black_hole_sphere,
    coordinate_frame,
    frame_dragging,
    grid_twist,
    spacetime_grid_3d,
    spin_arrow,
)
from blackhole.penrose import HORIZON, SPIN, penrose_decay
from blackhole.theme import BLUE, BLUE_PALE, DIM, GOLD, INK, RED, TEAL
from blackhole.trace_picture import trace_picture
from blackhole.waves import WaveSurface

# A slightly more deliberate pace keeps the equations readable while preserving
# the same sequence and motion.  All scene timings go through this helper.
TIME_SCALE = 1.5
SPACE_COLOR = ManimColor("#131923")


def duration(seconds: float) -> float:
    return TIME_SCALE * seconds


# The operators stay on the original TeX baseline throughout the four substitutions.
TERMS = (
    (r"ds^2", INK, r"Spacetime\\interval"),
    (r"-\left(1-\frac{r_s}{r}\right)c^2\,dt^2", GOLD, "Time dilation"),
    (r"\left(1-\frac{r_s}{r}\right)^{-1}dr^2", BLUE_PALE, "Radial stretching"),
    (r"r^2\,d\Omega^2", TEAL, r"Spherical\\geometry"),
)


def schwarzschild_metric() -> MathTex:
    interval, time, radial, angular = (tex for tex, _, _ in TERMS)
    metric = MathTex(interval, "=", time, "+", radial, "+", angular)
    metric.scale_to_fit_width(11.65)
    for term, (_, color, _) in zip(metric[::2], TERMS):
        term.set_color(color)
    return metric


def expand_glyphs(source, target) -> VGroup:
    """Let extra glyphs grow from the source without visibly cloning it."""
    if len(source) >= len(target):
        return VGroup(*source)

    slots = np.linspace(0, len(target) - 1, len(source)).round().astype(int)
    existing = dict(zip(slots, source, strict=True))
    glyphs = VGroup()
    for i, glyph in enumerate(target):
        if i in existing:
            glyphs.add(existing[i])
        else:
            nearest = np.argmin(np.abs(slots - i))
            seed = glyph.copy().scale(0.01).move_to(source[nearest]).set_opacity(0)
            glyphs.add(seed)
    return glyphs


def explain_in_place(scene, term, phrase):
    """Turn one term into words and restore its exact original outlines."""
    animated = expand_glyphs(term.copy(), phrase)
    original = animated.copy()
    label = expand_glyphs(phrase, term)
    scene.remove(term)
    scene.play(Transform(animated, label), run_time=duration(0.5))
    scene.wait(duration(0.8))
    scene.play(Transform(animated, original), run_time=duration(0.5))
    scene.remove(animated)
    scene.add(term)


def wrap_metric(metric: MathTex, radius: float) -> UpdateFromAlphaFunc:
    """Bend the TeX outlines around the horizon, preserving their arc length initially."""
    glyphs = metric.family_members_with_points()
    originals = [glyph.points.copy() for glyph in glyphs]
    ring_radius = (metric.width + 0.25) / TAU
    bend = squish_rate_func(smooth, 0, 0.71)
    contract = squish_rate_func(smooth, 0.65, 1)

    def wrap(_, alpha):
        turn, shrink = bend(alpha), contract(alpha)
        scale = 1 - shrink * (1 - radius / ring_radius)
        for glyph, points in zip(glyphs, originals):
            x, y = points[:, 0], points[:, 1] * (1 - shrink)
            angle = x * turn / ring_radius
            # sinc keeps the straight-line limit well defined at zero curvature.
            arc = x * np.sinc(angle / TAU)
            glyph.points[:, 0] = scale * (arc * np.cos(angle / 2) + y * np.sin(angle))
            glyph.points[:, 1] = scale * (
                ring_radius * turn - arc * np.sin(angle / 2) + y * np.cos(angle)
            )
        metric.set_opacity(1 - shrink**3)

    return UpdateFromAlphaFunc(metric, wrap, rate_func=linear, remover=True)


def kerr_metric():
    """Boyer–Lindquist coordinates, with a = J/(Mc), Σ = r²+a²cos²θ,
    Δ = r²-r_s r+a². The mixed term includes both symmetric metric entries.
    """
    first = MathTex(
        r"ds^2",
        "=",
        r"-\left(1-\frac{r_s r}{\Sigma}\right)c^2\,dt^2",
        r"-\frac{2r_s r a\sin^2\theta}{\Sigma}\,c\,dt\,d\phi",
    )
    second = MathTex(
        "+",
        r"\frac{\Sigma}{\Delta}\,dr^2",
        "+",
        r"\Sigma\,d\theta^2",
        "+",
        r"\left(r^2+a^2+\frac{r_s r a^2\sin^2\theta}{\Sigma}\right)"
        r"\sin^2\theta\,d\phi^2",
    )
    first[2].set_color(GOLD)
    second[1].set_color(BLUE_PALE)
    second[3].set_color(TEAL)
    second[5].set_color(TEAL)
    return VGroup(first, second).arrange(DOWN, buff=0.68).scale_to_fit_width(12.6)


def geometry_to_metric(camera, sphere, grid, metric):
    """Pair the visible geometry with TeX outlines in screen coordinates."""

    def project(mob):
        projected = mob.copy()
        points = camera.transform_points_pre_display(mob, mob.points.copy())
        points[:, 2] = 0
        return projected.set_points(points).set_shade_in_3d(False)

    # The sphere becomes ds². Pair each band of the grid with its equation
    # row from left to right, so each curve moves toward a nearby glyph.
    interval = VGroup(*metric[0][0].copy().family_members_with_points())
    rows = [
        VGroup(*metric[0][1:].copy().family_members_with_points()).sort(),
        VGroup(*metric[1].copy().family_members_with_points()).sort(),
    ]
    curves = []
    for curve in grid:
        projected = project(curve)
        if isinstance(curve, Circle):
            # Shorter arcs keep the rings from sweeping across the whole frame.
            curves.extend(projected.get_subcurve(i / 6, (i + 1) / 6) for i in range(6))
        else:
            curves.append(projected)
    curves.sort(key=lambda curve: -curve.get_y())
    split = round(len(curves) * len(rows[0]) / sum(map(len, rows)))
    source, target = VGroup(), VGroup()
    for band, row in zip((curves[:split], curves[split:]), rows, strict=True):
        parts = VGroup(*band).sort()
        source.add(*expand_glyphs(parts, row))
        target.add(*expand_glyphs(row, parts))

    # Draw the sphere last so it still occludes the grid at the start.
    source.add(*expand_glyphs(VGroup(project(sphere)), interval))
    target.add(*interval)
    return source, target


class KerrMetric(ThreeDScene):
    def construct(self):
        self.camera.should_apply_shading = False
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES, focal_distance=1e5)
        self.next_section("Einstein field equations")
        field = self.field_equations()
        self.next_section("Schwarzschild assumptions")
        vacuum = self.assumptions(field)
        self.next_section("Schwarzschild metric")
        metric = self.introduce_metric(vacuum)
        self.next_section("Term explanations")
        self.explain_terms(metric)
        self.next_section("Metric to geometry")
        sphere, grid, axes, labels = self.black_hole(metric)
        self.next_section("Psi asks about rotation")
        self.ask_about_rotation()
        self.next_section("Frame dragging")
        self.play(
            frame_dragging(grid, sphere.radius),
            spin_arrow(sphere.radius, self.camera.get_theta()),
            run_time=duration(4.4),
        )
        self.next_section("Kerr metric")
        metric = self.reveal_kerr_metric(sphere, grid, axes, labels)
        self.next_section("Can Psi stand still?")
        self.thought_experiment(metric)
        self.next_section("Static limit")
        self.static_limit(metric)
        self.next_section("Inside and outside the ergosphere")
        self.ergosphere()

    def field_equations(self):
        field = MathTex(
            r"G_{\mu\nu}",
            "=",
            r"\frac{8\pi G}{c^4}",
            r"T_{\mu\nu}",
            font_size=100,
        )
        field[0].set_color(TEAL)
        field[3].set_color(GOLD)
        self.play(Write(field), run_time=duration(0.9))
        self.wait(duration(0.75))
        self.play(field.animate.scale(0.76).move_to(UP * 1.15), run_time=duration(0.45))
        return field

    def assumptions(self, field):
        matter = MathTex(r"T_{\mu\nu}", "=", "0", color=GOLD, font_size=54)
        symmetry = MathTex(
            r"\mathrm{SO}(3)\subseteq\mathrm{Isom}(g)", color=TEAL, font_size=48
        )
        spin = MathTex("J=0", color=BLUE_PALE, font_size=54)
        conditions = VGroup(matter, symmetry, spin).arrange(RIGHT, buff=1.1).shift(DOWN)
        self.play(
            LaggedStart(*(Write(eq) for eq in conditions), lag_ratio=0.85),
            run_time=duration(1.45),
        )
        self.wait(duration(0.4))

        vacuum = MathTex(
            r"G_{\mu\nu}",
            "=",
            "0",
            r"\quad\Longleftrightarrow\quad",
            r"R_{\mu\nu}",
            "=",
            "0",
            font_size=72,
        ).move_to(field)
        vacuum[0].set_color(TEAL)
        vacuum[4].set_color(TEAL)
        # Only the vacuum condition removes the source term.
        self.play(
            ReplacementTransform(field[:2], vacuum[:2]),
            FadeOut(field[2:], target_position=vacuum[2], scale=0.2),
            TransformFromCopy(matter[2], vacuum[2], path_arc=-0.5),
            run_time=duration(0.6),
        )
        self.play(
            Write(vacuum[3]),
            Write(vacuum[4:]),
            FadeOut(conditions, shift=0.18 * DOWN),
            run_time=duration(0.65),
        )
        self.wait(duration(0.55))
        return vacuum

    def introduce_metric(self, vacuum):
        metric = schwarzschild_metric()
        # Pair the seven groups in reading order. In particular, the first
        # equals sign keeps its shape as it travels to the new baseline.
        self.remove(*vacuum)
        self.play(
            LaggedStart(
                *(
                    Transform(
                        expand_glyphs(source, target),
                        target,
                        replace_mobject_with_target_in_scene=True,
                    )
                    for source, target in zip(vacuum, metric, strict=True)
                ),
                lag_ratio=0.065,
            ),
            run_time=duration(1.05),
        )
        self.add(metric)
        self.wait(duration(1.15))
        return metric

    def explain_terms(self, metric):
        terms = metric[::2]
        for i, (term, (_, color, words)) in enumerate(zip(terms, TERMS)):
            phrase = Tex(words, font_size=33 if i == 0 else 37, color=color)[0].move_to(
                term
            )
            if i == 0:
                phrase.align_to(term, RIGHT)
            elif i == len(terms) - 1:
                phrase.align_to(term, LEFT)

            explain_in_place(self, term, phrase)

        self.add(metric)
        self.wait(duration(0.5))

    def black_hole(self, metric):
        radius = 1.0
        sphere = black_hole_sphere(radius)
        grid = spacetime_grid_3d(horizon_radius=radius)
        axes, labels = coordinate_frame()
        self.add_fixed_orientation_mobjects(sphere)
        sphere.set_opacity(0)

        def reveal(_, alpha):
            self.camera.background_color = interpolate_color(BLACK, SPACE_COLOR, alpha)
            sphere.set_opacity(alpha)

        self.play(
            wrap_metric(metric, radius),
            UpdateFromAlphaFunc(
                sphere, reveal, rate_func=squish_rate_func(smooth, 0.65, 1)
            ),
            run_time=duration(1.65),
        )

        # Expand a shallow grid first, then pull its throat down as the view tilts.
        seed = grid.copy().scale(0.19, about_point=ORIGIN).set_opacity(0)
        self.add(seed)
        self.move_camera(
            phi=68 * DEGREES,
            theta=-60 * DEGREES,
            frame_center=1.36 * IN,
            added_anims=[
                ReplacementTransform(seed, grid),
                FadeIn(axes, rate_func=squish_rate_func(smooth, 0.63, 1)),
            ],
            run_time=duration(1.55),
        )
        self.add_fixed_orientation_mobjects(*labels)
        self.move_camera(
            theta=-32 * DEGREES,
            phi=67 * DEGREES,
            added_anims=[FadeIn(labels, rate_func=squish_rate_func(smooth, 0, 0.12))],
            run_time=duration(3.8),
        )
        self.wait(duration(0.35))
        return sphere, grid, axes, labels

    def ask_about_rotation(self):
        psi = PsiCreature().to_corner(DL, buff=0.39)
        bubble = question_bubble().shift(4.06 * LEFT + 0.65 * DOWN)
        self.add_fixed_in_frame_mobjects(psi)
        self.play(FadeIn(psi, shift=1.95 * UP + 0.28 * RIGHT), run_time=duration(0.94))
        self.play(psi.blink(), run_time=duration(0.14))
        self.play(
            psi.animate.curious(self.camera.project_point(ORIGIN)),
            run_time=duration(0.38),
        )

        self.add_fixed_in_frame_mobjects(bubble)
        self.play(
            FadeIn(bubble, target_position=bubble.get_corner(DL), scale=0.12),
            run_time=duration(0.36),
        )
        self.wait(duration(1.26))
        self.play(psi.blink(), run_time=duration(0.15))
        self.wait(duration(0.42))
        self.play(
            FadeOut(bubble), FadeOut(psi, shift=0.38 * DOWN), run_time=duration(0.65)
        )
        self.remove_fixed_in_frame_mobjects(psi, bubble)

    def reveal_kerr_metric(self, sphere, grid, axes, labels):
        metric = kerr_metric()
        source, target = geometry_to_metric(self.camera, sphere, grid, metric)
        self.remove_fixed_orientation_mobjects(sphere)
        self.remove(sphere, grid)
        self.add_fixed_in_frame_mobjects(source)

        grid_parts = source[: -len(metric[0][0])]

        def finish_styles(_, alpha):
            self.camera.background_color = interpolate_color(SPACE_COLOR, BLACK, alpha)
            # Fill the letterforms as the grid strokes settle into their outlines.
            fill = smooth(max(0, (alpha - 0.65) / 0.35))
            for part in grid_parts:
                part.set_fill(opacity=part.get_fill_opacity() * fill)

        # Keep the angle fixed and make Cairo redraw the changing background.
        self.move_camera(
            theta=self.camera.get_theta(),
            added_anims=[
                Transform(source, target),
                FadeOut(axes, *labels, rate_func=squish_rate_func(smooth, 0, 0.55)),
                UpdateFromAlphaFunc(VGroup(), finish_styles, remover=True),
            ],
            run_time=duration(1.26),
        )
        self.remove_fixed_orientation_mobjects(*labels)
        self.remove_fixed_in_frame_mobjects(source)
        self.remove(source)
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES, frame_center=ORIGIN)
        self.add(metric)
        self.wait(duration(1.2))
        return metric

    def thought_experiment(self, metric):
        observer = PsiCreature().scale_to_fit_height(1.55).to_edge(DOWN, buff=0.18)
        question = Tex("Which case is true?", font_size=44).next_to(
            observer, UP, buff=0.29
        )
        self.add_fixed_in_frame_mobjects(metric, observer)
        self.set_camera_orientation(
            phi=VIEW_TILT, frame_center=1.14 * IN / np.sin(VIEW_TILT)
        )
        offset = 3.43
        visions = VGroup(KerrView(-offset), KerrView(offset, stationary=True))
        # Hold the equation in screen space so it can leave as the two views appear.
        self.change_backdrop(
            BLACK,
            SPACE_COLOR,
            FadeOut(
                metric, shift=0.23 * UP, rate_func=squish_rate_func(smooth, 0, 0.46)
            ),
            FadeIn(observer, shift=0.8 * UP),
            FadeIn(visions, rate_func=squish_rate_func(smooth, 0.38, 1)),
            seconds=1.14,
        )
        self.remove_fixed_in_frame_mobjects(metric)

        def advance(start, end, *acting):
            def orbit(pair, alpha):
                for view in pair:
                    view.pose(start + (end - start) * alpha)

            self.play(
                UpdateFromAlphaFunc(visions, orbit, rate_func=linear),
                *acting,
                run_time=duration(5.4 * (end - start)),
            )

        advance(
            0, 0.10, observer.animate.tilt(10 * DEGREES).look_at(offset * LEFT + UP)
        )
        self.add_fixed_in_frame_mobjects(question)
        advance(0.10, 0.29, Write(question))
        advance(0.29, 0.46)
        advance(
            0.46,
            0.58,
            observer.animate.tilt(-20 * DEGREES).look_at(offset * RIGHT + UP),
        )
        advance(0.58, 1)
        self.change_backdrop(
            SPACE_COLOR, BLACK, FadeOut(visions, observer, question), seconds=0.5
        )
        self.remove_fixed_in_frame_mobjects(observer, question)
        self.set_camera_orientation(phi=0, frame_center=ORIGIN)
        self.play(FadeIn(metric), run_time=duration(0.6))
        self.wait(duration(0.55))

    def change_backdrop(self, start, end, *animations, seconds):
        def shade(_, alpha):
            self.camera.background_color = interpolate_color(start, end, alpha)

        self.move_camera(
            theta=self.camera.get_theta(),
            added_anims=[
                *animations,
                UpdateFromAlphaFunc(VGroup(), shade, remover=True),
            ],
            run_time=duration(seconds),
        )

    def ergosphere(self):
        self.set_camera_orientation(phi=VIEW_TILT, frame_center=0.54 * IN)
        view = KerrView(large=True)
        shell = LayeredErgosphere(view.radius, VIEW_TILT)
        outside = PsiCreature().scale_to_fit_height(0.94).look_at(3 * LEFT)
        outside.rotate(VIEW_TILT, axis=RIGHT).move_to(3.38 * RIGHT + 1.72 * DOWN)
        caption = (
            VGroup(
                Tex("Ergosphere", color=TEAL, font_size=52),
                ergosphere_interval().scale(0.72),
            )
            .arrange(RIGHT, buff=0.64)
            .shift(3.14 * UP)
        )
        self.change_backdrop(BLACK, SPACE_COLOR, FadeIn(view), seconds=0.72)
        self.add_fixed_in_frame_mobjects(caption)
        self.play(
            FadeIn(shell),
            Write(caption),
            FadeIn(outside),
            run_time=duration(0.94),
        )

        def orbit(_, t):
            view.pose(t)
            shell.turn(TAU * 0.31 * t)

        self.play(
            UpdateFromAlphaFunc(VGroup(view, shell), orbit, rate_func=linear),
            run_time=duration(5.7),
        )

    def static_limit(self, metric):
        reduced = self.set_spatial_differentials_to_zero(metric)
        line = self.expand_time_term(reduced)
        self.solve_static_limit(line)

    def set_spatial_differentials_to_zero(self, metric):
        first, second = metric

        # Each affected TeX term ends in dφ or in a squared differential.
        # Keep the coefficient and the rest of the equation perfectly still.
        def substitute(*terms):
            replacements = []
            for term in terms:
                squared = term is not first[3]
                tail = term[-3:] if squared else term[-2:]
                replacement = MathTex(
                    r"\cdot 0^2" if squared else r"\cdot 0",
                    color=term.get_color(),
                    font_size=first.font_size,
                )
                baseline = second[0] if squared else first[1]
                replacement.set_x(tail.get_x()).shift(
                    (baseline.get_y() - replacement[0][0].get_y()) * UP
                )
                replacements.append(Transform(tail, replacement[0]))
            self.play(*replacements, run_time=duration(0.48))
            self.wait(duration(0.32))

        def zero_after(operator, color):
            zero = MathTex("0", color=color, font_size=first.font_size)
            return zero.next_to(operator, RIGHT, buff=0.14).shift(0.04 * UP)

        for index in (0, 2):
            plus, term = second[index : index + 2]
            rest = second[index + 2 :]
            substitute(term)
            zero = zero_after(plus, term.get_color())
            compact = VGroup(plus.copy(), zero)
            shift = (term.get_right()[0] - zero.get_right()[0]) * 0.5 * RIGHT
            self.play(
                ReplacementTransform(VGroup(plus, term), compact.shift(shift)),
                rest.animate.shift(-shift),
                run_time=duration(0.45),
            )
            self.play(FadeOut(compact), rest.animate.set_x(0), run_time=duration(0.34))

        # dφ occurs twice. Bring the two zeros together on the same baseline.
        substitute(first[3], second[5])
        time = first[:3]
        zeros = MathTex(r"{}-0", "+0", font_size=first.font_size)
        zeros[1].set_color(TEAL)
        zeros.next_to(time, RIGHT, buff=0.14)
        zeros.shift((first[1].get_y() - zeros[0][0].get_y()) * UP)
        dx = -VGroup(time, zeros).get_x() * RIGHT
        zeros.shift(dx)
        self.play(
            time.animate.shift(dx),
            ReplacementTransform(first[3], zeros[0]),
            ReplacementTransform(second[4:], zeros[1]),
            run_time=duration(0.64),
        )
        self.wait(duration(0.36))
        reduced = time.copy().scale_to_fit_width(8.6).center()
        self.play(
            FadeOut(zeros), ReplacementTransform(time, reduced), run_time=duration(0.55)
        )
        self.wait(duration(0.56))
        return reduced

    def expand_time_term(self, line):
        def equation(fraction, factor):
            result = MathTex(
                r"ds^2",
                "=",
                r"-\left(1-" + fraction + r"\right)" + factor + r"\,dt^2",
                font_size=62,
            )
            result[2].set_color(GOLD)
            return result

        def change(source, target):
            self.play(
                ReplacementTransform(source[:2], target[:2]),
                ReplacementTransform(expand_glyphs(source[2], target[2]), target[2]),
                run_time=duration(0.67),
            )
            self.add(target)
            self.wait(duration(0.54))
            return target

        line = change(line, equation(r"\frac{2GMr}{c^2\Sigma}", r"c^2"))
        line = change(line, equation(r"\frac{2GMr}{c^2(r^2+a^2\cos^2\theta)}", r"c^2"))
        # Substitute G = c = 1 directly into the expanded coefficient.
        return change(line, equation(r"\frac{2Mr}{r^2+a^2\cos^2\theta}", ""))

    def solve_static_limit(self, line):
        full = MathTex(
            line[2].tex_string, "=", r"g_{tt}\,dt^2", "<0", font_size=62
        ).shift(0.53 * UP)
        full[0].set_color(GOLD)
        full[2].set_color(GOLD)
        time, comparison = full[0], full[1:]
        words = Tex("for timelike particles", font_size=46, color=DIM).shift(
            1.08 * DOWN
        )
        self.play(
            FadeOut(line[:2]),
            ReplacementTransform(line[2], time),
            run_time=duration(0.52),
        )
        self.play(Write(comparison), FadeIn(words), run_time=duration(0.76))
        self.wait(duration(1.08))
        inequality = MathTex(time.tex_string, "<0", font_size=62)
        inequality[0].set_color(GOLD)
        self.play(
            FadeOut(comparison[:2], words, rate_func=squish_rate_func(smooth, 0, 0.48)),
            ReplacementTransform(VGroup(time, comparison[2]), inequality),
            run_time=duration(0.62),
        )
        self.wait(duration(0.6))

        # dt² and Σ are positive. Complete the square and take the exterior root.
        steps = [
            r"1-\frac{2Mr}{r^2+a^2\cos^2\theta}>0",
            r"r^2+a^2\cos^2\theta>2Mr",
            r"r^2-2Mr+a^2\cos^2\theta>0",
            r"(r-M)^2>M^2-a^2\cos^2\theta",
            r"r-M>\sqrt{M^2-a^2\cos^2\theta}",
        ]
        current = VGroup(*inequality[0], *inequality[1])
        self.remove(inequality)
        self.add(current)
        for step in steps:
            target = MathTex(step, font_size=60)[0]
            self.play(ReplacementTransform(current, target), run_time=duration(0.56))
            self.wait(duration(0.52))
            current = target

        limit = MathTex(
            r"r>",
            r"r_{\rm ergo}(\theta)",
            r"= M+\sqrt{M^2-a^2\cos^2\theta}",
            font_size=60,
        )
        limit[1].set_color(TEAL)
        self.play(
            ReplacementTransform(current, VGroup(*limit[0], *limit[2][1:])),
            FadeIn(limit[1], limit[2][0]),
            run_time=duration(0.74),
        )
        self.add(limit)
        self.wait(duration(0.68))
        # For a spinning hole the strict ordering holds off the rotation axis.
        # At the poles the two surfaces meet.
        result = MathTex(
            *limit.tex_strings,
            ">",
            r"r_+",
            r"=M+\sqrt{M^2-a^2}",
            font_size=54,
        ).scale_to_fit_width(12.95)
        result[1].set_color(TEAL)
        result[4].set_color(BLUE_PALE)
        self.play(ReplacementTransform(limit, result[:3]), run_time=duration(0.52))
        self.play(Write(result[3:]), run_time=duration(0.75))
        self.wait(duration(1.62))
        self.play(FadeOut(result), run_time=duration(0.46))


def ergosphere_interval():
    interval = MathTex(r"r_+", r"< r <", r"r_{\rm ergo}(\theta)", font_size=63)
    interval[0].set_color(BLUE_PALE)
    interval[2].set_color(TEAL)
    return interval


class PenroseProcess(ThreeDScene):
    """From the sign of the conserved energy to one equatorial Kerr decay."""

    # Manim measures phi from the spin axis. Keep an oblique view even
    # during the close-up so the trajectories and grid retain their depth.
    tilt = 34 * DEGREES

    def construct(self):
        self.camera.should_apply_shading = False
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES, focal_distance=1e5)
        self.next_section("Energy in general relativity")
        energy = self.conserved_energy()
        self.angular_velocity(energy)
        self.next_section("The Penrose process")
        self.extraction()

    def conserved_energy(self):
        title = Tex("Energy in general relativity", font_size=54).shift(3.04 * UP)
        prefactor = r"m\frac{dt}{d\tau}"
        energy = MathTex(
            r"E_\infty",
            "=",
            "-",
            prefactor,
            r"\bigl(",
            "g_{tt}",
            "+",
            r"g_{t\phi}",
            r"\Omega",
            r"\bigr)",
            font_size=66,
        )
        energy[5].set_color(GOLD)
        energy[7].set_color(RED)
        energy[8].set_color(TEAL)
        energy.shift(1.15 * UP)
        self.play(Write(title), run_time=duration(0.65))
        self.play(Write(energy), run_time=duration(1.05))
        self.wait(duration(0.65))

        future = MathTex(
            r"\frac{dt}{d\tau}>0",
            r"\quad\text{for future-directed particles outside the black hole}",
            font_size=43,
        ).shift(0.74 * DOWN)
        spin = MathTex(
            r"g_{t\phi}<0",
            r"\quad\text{assuming the black hole rotates in the }{+}\phi\text{ direction}",
            font_size=43,
        ).shift(2.17 * DOWN)
        spin.shift((future[1].get_left()[0] - spin[1].get_left()[0]) * RIGHT)
        conditions = VGroup(future, spin)
        conditions.set_x(0).scale_to_fit_width(12.3)
        spin[0].set_color(RED)
        for condition, source in ((future, energy[3][1:]), (spin, energy[7])):
            self.play(TransformFromCopy(source, condition[0]), run_time=duration(0.5))
            self.play(Write(condition[1]), run_time=duration(0.85))
        self.wait(duration(1.08))

        signed = MathTex(
            r"E_\infty",
            "=",
            prefactor,
            r"\bigl(",
            r"|g_{t\phi}|",
            r"\Omega",
            "-",
            "g_{tt}",
            r"\bigr)",
            font_size=66,
        ).move_to(energy)
        signed[4].set_color(RED)
        signed[5].set_color(TEAL)
        signed[7].set_color(GOLD)
        # Move the two summands past each other on separate baselines.
        self.play(
            energy[5].animate.shift(0.53 * DOWN),
            energy[7:9].animate.shift(0.53 * UP),
            FadeOut(energy[6]),
            run_time=duration(0.36),
        )
        self.play(
            ReplacementTransform(energy[:2], signed[:2]),
            ReplacementTransform(energy[3:5], signed[2:4]),
            ReplacementTransform(energy[7:9], signed[4:6]),
            ReplacementTransform(energy[2], signed[6]),
            ReplacementTransform(energy[5], signed[7]),
            ReplacementTransform(energy[9], signed[8]),
            run_time=duration(0.83),
        )
        self.add(signed)
        self.wait(duration(1.22))
        self.play(
            FadeOut(title, future, spin),
            signed.animate.shift(1.15 * UP),
            run_time=duration(0.46),
        )
        return signed

    def angular_velocity(self, energy):
        inside = (
            VGroup(
                ergosphere_interval().scale(0.78),
                MathTex(r"\Longrightarrow", font_size=52),
                MathTex(r"g_{tt}>0", color=GOLD, font_size=52),
            )
            .arrange(RIGHT, buff=0.55)
            .shift(0.56 * UP)
        )
        omega = MathTex(
            r"\Omega", "=", r"\frac{d\phi}{dt}", font_size=58, color=TEAL
        ).shift(1.38 * DOWN)
        self.play(Write(inside[:2]), run_time=duration(0.68))
        self.play(TransformFromCopy(energy[7], inside[2]), run_time=duration(0.52))
        self.play(
            TransformFromCopy(energy[5], omega[0]),
            Write(omega[1:]),
            run_time=duration(0.72),
        )
        self.wait(duration(0.94))
        threshold = MathTex(
            r"\Omega",
            r"<\frac{g_{tt}}{|g_{t\phi}|}",
            r"\quad\Longrightarrow\quad",
            r"E_\infty<0",
            font_size=58,
        ).move_to(omega)
        threshold[0].set_color(TEAL)
        threshold[3].set_color(RED)
        self.play(
            ReplacementTransform(omega[0], threshold[0]),
            ReplacementTransform(omega[1:], threshold[1]),
            run_time=duration(0.7),
        )
        self.play(
            Write(threshold[2]),
            TransformFromCopy(energy[0], threshold[3]),
            run_time=duration(0.63),
        )
        self.wait(duration(1.3))
        self.play(FadeOut(energy, inside, threshold), run_time=duration(0.48))

    def extraction(self):
        parent, captured, escaping = penrose_decay()
        incoming = ParticleTrack(parent, BLUE, 0.85, RIGHT + DOWN, tilt=self.tilt)
        negative = ParticleTrack(captured, RED, 0.5, DOWN, tilt=self.tilt)
        positive = ParticleTrack(escaping, GOLD, 0.48, LEFT, tilt=self.tilt)
        introductory_tilt = 56 * DEGREES
        self.set_camera_orientation(phi=introductory_tilt)
        grid = spacetime_grid_3d(HORIZON, 5.2)
        grid.stretch(0.65, 2, about_point=ORIGIN)
        for curve in grid:
            curve.set_stroke(opacity=curve.get_stroke_opacity() * 0.31)
        twist = grid_twist(grid, HORIZON)
        twist(TAU * 0.24)
        # Split the mesh at the visible limb so the near side covers both
        # fragments. Use the same spin as the geodesics at the crossing.
        shell = TransparentErgosphere(
            HORIZON, SPIN, introductory_tilt, meridian_count=20
        )
        hole = black_hole_sphere(HORIZON).set_z_index(1)
        self.add_fixed_orientation_mobjects(hole)
        title = Tex("The Penrose process", font_size=52).shift(3.22 * UP)
        self.add_fixed_in_frame_mobjects(title)

        def reveal(_, t):
            self.camera.background_color = interpolate_color(BLACK, SPACE_COLOR, t)

        self.move_camera(
            theta=self.camera.get_theta(),
            added_anims=[
                FadeIn(grid, shell, hole),
                Write(title),
                UpdateFromAlphaFunc(VGroup(), reveal, remover=True),
            ],
            run_time=duration(0.85),
        )
        # Once the tilt settles, let the silhouette zoom with the geometry.
        center = 0.1 * UP
        self.move_camera(
            phi=self.tilt,
            frame_center=center,
            added_anims=[
                UpdateFromAlphaFunc(
                    shell,
                    lambda surface, t: surface.orient(self.camera.get_phi()),
                ),
            ],
            run_time=duration(1.25),
        )
        self.remove_fixed_orientation_mobjects(hole)
        hole.rotate(self.tilt, axis=RIGHT)
        # Point to the shell's equator without replacing the 3D surface.
        leader = Line(
            np.sqrt(2) * (RIGHT + UP),
            2.46 * RIGHT + 2 * UP,
            color=TEAL,
            stroke_width=1.9,
        )
        label = Tex("Ergosphere", color=TEAL, font_size=37).next_to(
            leader.get_end(), RIGHT, buff=0.12
        )
        label.rotate(self.tilt, axis=RIGHT)
        self.play(
            Create(leader),
            Write(label),
            run_time=duration(0.72),
        )

        def drag(start, end):
            def update(_, alpha):
                phase = start + (end - start) * alpha
                twist(TAU * (0.24 + 0.62 * phase), drift=TAU * 0.16 * phase)
                # Leave the eyes between meridians during the split hold.
                shell.turn(TAU * 0.31 * phase)

            return UpdateFromAlphaFunc(VGroup(grid, shell), update, rate_func=linear)

        entry = MathTex(r"E_{\rm in}=1", color=BLUE_PALE, font_size=45).next_to(
            incoming.actor, UP, buff=0.48
        )
        entry.rotate(self.tilt, axis=RIGHT)
        self.play(
            FadeIn(incoming), Write(entry), drag(0, 0.05), run_time=duration(0.84)
        )
        self.wait(duration(0.54))
        self.play(
            incoming.travel(parent.time[0], -5),
            drag(0.05, 0.35),
            FadeOut(entry, rate_func=squish_rate_func(smooth, 0.05, 0.35)),
            FadeOut(leader, label, rate_func=squish_rate_func(smooth, 0.46, 0.70)),
            run_time=duration(2.95),
        )
        self.move_camera(
            zoom=1.95,
            frame_center=0.80 * UP,
            added_anims=[
                incoming.travel(-5, 0, height=0.66),
                drag(0.35, 0.49),
                FadeOut(title),
            ],
            run_time=duration(1.38),
        )
        self.remove_fixed_in_frame_mobjects(title)
        self.play(incoming.actor.blink(), run_time=duration(0.15))

        # Slow the common time coordinate for the decay. Both fragments
        # originate on the same event and continue on distinct geodesics.
        split_time = 1.65
        self.play(
            FadeOut(incoming.trail),
            ReplacementTransform(incoming.actor, negative.actor),
            TransformFromCopy(incoming.actor, positive.actor),
            run_time=duration(0.25),
        )
        self.add(negative, positive)
        self.play(
            negative.travel(0, split_time),
            positive.travel(0, split_time),
            drag(0.49, 0.53),
            run_time=duration(0.78),
        )
        falling = MathTex(
            r"E_-", "=", f"{captured.energy:.2f}", color=RED, font_size=26
        )
        falling.next_to(negative.actor, RIGHT, buff=0.18).shift(0.86 * UP)
        leaving = MathTex(
            r"E_+", "=", f"{escaping.energy:.2f}", color=GOLD, font_size=26
        )
        leaving.next_to(positive.actor, LEFT, buff=0.18).shift(0.92 * UP)
        for annotation in (falling, leaving):
            annotation.rotate(self.tilt, axis=RIGHT)
            annotation.set_stroke(SPACE_COLOR, width=4, background=True)
            annotation.set_z_index(3)
        self.play(Write(falling), Write(leaving), run_time=duration(0.55))
        self.wait(duration(1.05))

        # The opaque horizon masks the captured fragment. Its conserved
        # energy becomes the change in the black hole's mass.
        absorbed = (
            MathTex(
                r"\Delta E_{\rm BH}",
                "=",
                f"{captured.energy:.2f}",
                color=RED,
                font_size=21,
            )
            .rotate(self.tilt, axis=RIGHT)
            .set_stroke(BLACK, width=4, background=True)
            .set_z_index(3)
        )
        end = captured.time[-1]
        self.play(
            negative.travel(split_time, end),
            positive.travel(split_time, end),
            FadeOut(leaving),
            drag(0.53, 0.6),
            run_time=duration(1.04),
        )
        self.play(
            ReplacementTransform(falling, absorbed),
            FadeOut(negative),
            run_time=duration(0.6),
        )
        self.wait(duration(0.64))
        self.move_camera(
            zoom=1,
            frame_center=center,
            added_anims=[
                positive.travel(end, 8.5, height=0.81),
                drag(0.6, 0.74),
                FadeOut(absorbed),
            ],
            run_time=duration(1.28),
        )
        balance = MathTex(r"E_{\rm in}", "=", r"E_-", "+", r"E_+", font_size=52)
        balance[0].set_color(BLUE_PALE)
        balance[2].set_color(RED)
        balance[4].set_color(GOLD)
        balance.rotate(self.tilt, axis=RIGHT).shift(
            center + 3.2 * UP / np.cos(self.tilt)
        )
        balance.set_stroke(SPACE_COLOR, width=5, background=True)
        self.play(
            positive.travel(8.5, escaping.time[-1]),
            drag(0.74, 1),
            Write(balance, rate_func=squish_rate_func(smooth, 0.05, 0.46)),
            run_time=duration(2.68),
        )
        self.energy_gain(balance, positive.actor, captured.energy, escaping.energy)

    def energy_gain(self, balance, actor, absorbed, output):
        numbers = (
            MathTex("1", "=", f"({absorbed:.2f})", "+", f"{output:.2f}", font_size=54)
            .rotate(self.tilt, axis=RIGHT)
            .move_to(balance)
        )
        for old, new in zip(balance, numbers, strict=True):
            new.set_color(old.get_color())
        self.play(
            ReplacementTransform(balance, numbers),
            actor.animate.raise_arm().look_at(balance.get_center()),
            run_time=duration(0.72),
        )
        self.wait(duration(0.83))
        gain = (
            MathTex(r"E_{\rm out}", "=", f"{output:.2f}", r"E_{\rm in}", font_size=56)
            .rotate(self.tilt, axis=RIGHT)
            .move_to(numbers)
        )
        gain[0].set_color(GOLD)
        gain[2].set_color(GOLD)
        gain[3].set_color(BLUE_PALE)
        self.play(ReplacementTransform(numbers, gain), run_time=duration(0.73))
        self.wait(duration(1.68))


CHAPTER_3_ASSETS = Path(__file__).resolve().parents[1] / "assets" / "superradiance"
AREA_FACTOR = r"\frac{\kappa}{8\pi}"
HORIZON_SPIN = r"\Omega_H"


def first_law_line(*parts, size=105):
    """Keep the symbols recognizable as the first law is rearranged."""
    colors = {"dM": GOLD, "dA": BLUE_PALE, "dJ": TEAL, HORIZON_SPIN: RED}
    line = MathTex(*parts, font_size=size)
    for token, part in zip(line, parts, strict=True):
        if part in colors:
            token.set_color(colors[part])
    return line


class BlackHoleSuperradiance(Scene):
    """From Zel'dovich's rotating cylinder to amplified scalar waves."""

    def construct(self):
        self.next_section("Zel'dovich's rotating cylinder")
        self.papers()
        self.next_section("The first law")
        self.first_law()
        self.next_section("Hawking's area theorem")
        area = self.area_theorem()
        bound = self.energy_bound(area)
        self.next_section("Incoming scalar wave")
        mode = self.incident_wave(bound)
        self.next_section("Energy and angular momentum fluxes")
        transfer = self.mode_fluxes(mode)
        self.next_section("Superradiance")
        factored = self.substitute_flux(bound, transfer)
        self.amplification(factored)

    def papers(self):
        pages = Group(
            *(
                ImageMobject(
                    str(CHAPTER_3_ASSETS / f"zeldovich-{year}.png")
                ).scale_to_fit_height(7.4)
                for year in (1971, 1972)
            )
        ).arrange(RIGHT, buff=0.42)

        # Page 180 starts with references from the preceding article. Locate
        # the titles in normalized page coordinates measured from the top left.
        def highlight(page, x, y, width, height):
            return Rectangle(
                width=width * page.width,
                height=height * page.height,
                stroke_width=0,
                fill_color="#FFD54D",
                fill_opacity=0.34,
            ).move_to(
                page.get_corner(UP + LEFT)
                + x * page.width * RIGHT
                + y * page.height * DOWN,
                aligned_edge=UP + LEFT,
            )

        titles = VGroup(
            highlight(pages[0], 0.086, 0.289, 0.434, 0.023),
            highlight(pages[1], 0.073, 0.062, 0.709, 0.036),
        )
        self.play(FadeIn(pages), run_time=duration(0.52))
        self.wait(duration(0.53))
        for title in titles:
            full = title.copy()
            title.stretch(0.001, 0, about_edge=LEFT)
            self.play(Transform(title, full), run_time=duration(0.58))
            self.wait(duration(1.04))
        self.play(FadeOut(pages), FadeOut(titles), run_time=duration(0.46))

    def first_law(self):
        heading = Tex("First Law of Black Hole Thermodynamics", font_size=51)
        heading.shift(2.8 * UP)
        law = first_law_line(
            "dM", "=", AREA_FACTOR, "dA", "+", HORIZON_SPIN, "dJ", size=80
        )
        # Leave room for the full-size labels without moving the operators.
        centers = (-4.06, -2.83, -1.60, -0.02, 1.36, 2.73, 4.31)
        for token, x in zip(law, centers, strict=True):
            token.set_x(x)
        law.set_x(0)
        self.play(Write(heading), run_time=duration(0.78))
        self.play(Write(law), run_time=duration(0.96))
        self.wait(duration(0.7))

        mass, equals, factor, area, _, omega, momentum = law
        # Include the rule in the morph so it spans the longer numerator.
        # Keep the denominator fixed and outside the animated group.
        numerator = VGroup(factor[0], factor[1])
        self.remove(factor)
        self.add(numerator, *factor[2:])
        for term, words, edge in (
            (mass, r"Black hole\\mass (energy)", RIGHT),
            (numerator, r"Surface\\gravity", ORIGIN),
            (area, r"Horizon\\area", ORIGIN),
            (omega, r"Horizon\\angular\\velocity", ORIGIN),
            (momentum, r"Angular\\momentum", LEFT),
        ):
            label = Tex(words, font_size=52, color=term.get_color())[0]
            if term is numerator:
                label.next_to(factor[1], UP, buff=0.16)
                rule = factor[1].copy().stretch_to_fit_width(label.width + 0.06)
                label = VGroup(*label, rule)
            else:
                label.move_to(term, aligned_edge=edge).set_y(equals.get_y())
            explain_in_place(self, term, label)

        self.add(law)
        self.wait(duration(0.4))
        self.play(FadeOut(heading), FadeOut(law), run_time=duration(0.46))

    def area_theorem(self):
        portrait = ImageMobject(str(CHAPTER_3_ASSETS / "hawking.jpg"))
        portrait.scale_to_fit_height(6.4)
        center = 2.48 * RIGHT + 0.95 * UP
        bubble = side_speech_outline().scale(1.08, about_point=ORIGIN).shift(center)
        bubble.stretch(1.42, 1, about_point=center)
        area = first_law_line("dA", r"\geq", "0", size=104)
        area.move_to(center + 0.72 * UP)
        meaning = Tex(
            r"The horizon area never decreases\\"
            r"if matter satisfies the\\"
            r"weak energy condition.",
            font_size=32,
        ).move_to(center + 0.55 * DOWN)
        # This ordering brings out the glasses before the busy background.
        self.play(trace_picture(portrait, seed=352), run_time=duration(1.2))
        self.wait(duration(0.16))
        self.play(
            portrait.animate.scale_to_fit_height(5.65).move_to(3.35 * LEFT),
            run_time=duration(0.58),
        )
        self.play(Create(bubble), run_time=duration(0.49))
        self.play(Write(area), run_time=duration(0.62))
        self.play(Write(meaning), run_time=duration(0.72))
        self.wait(duration(2.4))
        self.play(
            FadeOut(portrait),
            FadeOut(bubble),
            FadeOut(meaning),
            area.animate.move_to(ORIGIN),
            run_time=duration(0.54),
        )
        self.wait(duration(0.51))
        return area

    def energy_bound(self, area):
        # Multiplying by the nonnegative coefficient also covers extremal Kerr.
        sign = MathTex(r"\kappa", r"\geq 0", font_size=104)
        sign.move_to(2.39 * LEFT)
        self.play(
            area.animate.shift(1.8 * RIGHT),
            Write(sign, rate_func=squish_rate_func(smooth, 0.32, 1)),
            run_time=duration(0.77),
        )
        self.wait(duration(0.46))
        product = first_law_line(AREA_FACTOR, "dA", r"\geq", "0")
        self.play(
            ReplacementTransform(area, product[1:]),
            ReplacementTransform(sign[0], product[0][0]),
            Write(product[0][1:], rate_func=squish_rate_func(smooth, 0.35, 1)),
            FadeOut(sign[1], rate_func=squish_rate_func(smooth, 0, 0.35)),
            run_time=duration(0.68),
        )
        self.wait(duration(0.75))

        chain = first_law_line(
            "dM",
            "-",
            HORIZON_SPIN,
            "dJ",
            "=",
            AREA_FACTOR,
            "dA",
            r"\geq",
            "0",
            size=84,
        )
        # Keep the area inequality intact as the first law supplies its left side.
        self.play(
            ReplacementTransform(
                product, chain[5:], rate_func=squish_rate_func(smooth, 0, 0.65)
            ),
            Write(chain[:5], rate_func=squish_rate_func(smooth, 0.3, 1)),
            run_time=duration(1.25),
        )
        self.wait(duration(1.22))
        result = first_law_line("dM", "-", HORIZON_SPIN, "dJ", r"\geq", "0")
        self.play(
            FadeOut(chain[4:7], scale=0.2, target_position=result[4]),
            ReplacementTransform(chain[:4], result[:4]),
            ReplacementTransform(chain[7:], result[4:]),
            run_time=duration(0.68),
        )
        self.wait(duration(1.15))
        return result

    def wave_shot(self, start, end, seconds):
        """Continue the same packet across the pause for the derivation."""
        surface = WaveSurface(960 if self.camera.pixel_width < 1000 else 1650)
        image = ImageMobject(surface.frame(start)).scale_to_fit_width(surface.width)
        image.shift(0.71 * DOWN).set_z_index(-2)
        self.add(image)

        def scatter(mob, alpha):
            pixels = mob.get_pixel_array()
            pixels[:] = surface.frame(start + (end - start) * alpha)
            pixels[:, :, 3] = round(255 * smooth(min(1, alpha / 0.09)))

        self.play(
            UpdateFromAlphaFunc(image, scatter, rate_func=linear),
            run_time=duration(seconds),
        )
        return image

    def incident_wave(self, bound):
        mode = MathTex(
            r"\Phi_{\rm in}",
            r"\sim",
            r"\frac{S(\theta)}{r}",
            r"e^{i(m\phi-\omega t-kr)}",
            font_size=68,
        ).shift(2.94 * UP)
        mode[0].set_color(BLUE_PALE)
        phase = mode[3]
        phase[3].set_color(TEAL)  # m
        phase[6].set_color(GOLD)  # omega
        self.play(FadeOut(bound), run_time=duration(0.38))
        self.play(Write(mode), run_time=duration(0.84))
        field = self.wave_shot(-122, -6, 4.4)
        self.play(FadeOut(field), run_time=duration(0.43))
        return mode

    def mode_fluxes(self, mode):
        # The t and phi derivatives do not depend on the radial solution.
        angular = MathTex(r"\partial_\phi\Phi", "=", "i", "m", r"\Phi", font_size=65)
        temporal = MathTex(
            r"\partial_t\Phi", "=", "-i", r"\omega", r"\Phi", font_size=65
        )
        VGroup(angular, temporal).arrange(RIGHT, buff=1.46)
        angular[3].set_color(TEAL)
        temporal[3].set_color(GOLD)
        for derivative, source in ((angular, mode[3][3:5]), (temporal, mode[3][6:8])):
            self.play(
                Write(derivative[:3]),
                TransformFromCopy(source, derivative[3:]),
                run_time=duration(0.77),
            )
        self.wait(duration(0.73))
        relation = MathTex(
            r"\partial_\phi\Phi",
            "=",
            r"\frac{m}{\omega}",
            r"(-\partial_t\Phi)",
            font_size=73,
        ).shift(1.38 * UP)
        color_ratio(relation[2])
        self.play(
            FadeOut(mode),
            ReplacementTransform(angular[:2], relation[:2]),
            ReplacementTransform(VGroup(angular[3], temporal[3]), relation[2]),
            ReplacementTransform(temporal[0], relation[3]),
            FadeOut(VGroup(angular[2], angular[4], temporal[1:3], temporal[4])),
            run_time=duration(0.75),
        )

        stress = MathTex(
            r"T^r{}_\nu",
            "=",
            r"\operatorname{Re}\!\left[(\partial^r\Phi)^*"
            r"\,\partial_\nu\Phi\right]",
            r"\qquad \nu=t,\phi",
            font_size=59,
        ).shift(1.25 * DOWN)
        self.play(Write(stress), run_time=duration(1.05))
        self.wait(duration(0.94))
        flux = MathTex(
            r"T^r{}_\phi", "=", r"\frac{m}{\omega}", r"(-T^r{}_t)", font_size=86
        )
        color_ratio(flux[2])
        flux[0].set_color(TEAL)
        flux[3].set_color(GOLD)
        self.play(
            ReplacementTransform(relation, flux),
            FadeOut(stress),
            run_time=duration(0.73),
        )

        for term, words, edge in (
            (flux[0], r"Angular momentum\\flux", RIGHT),
            (flux[3], r"Energy\\flux", LEFT),
        ):
            label = Tex(words, color=term.get_color(), font_size=44)[0]
            label.move_to(term, aligned_edge=edge).set_y(flux[1].get_y())
            explain_in_place(self, term, label)
        transfer = first_law_line("dJ", "=", r"\frac{m}{\omega}", "dM", size=89)
        color_ratio(transfer[2])
        self.add(flux)
        self.play(ReplacementTransform(flux, transfer), run_time=duration(0.7))
        self.wait(duration(0.79))
        return transfer

    def substitute_flux(self, bound, transfer):
        bound.scale(0.8)
        self.play(
            transfer.animate.scale(0.83).shift(2.45 * UP),
            FadeIn(bound, rate_func=squish_rate_func(smooth, 0.48, 1)),
            run_time=duration(0.84),
        )
        self.wait(duration(0.53))
        substituted = first_law_line(
            "dM", "-", HORIZON_SPIN, r"\frac{m}{\omega}", "dM", r"\geq", "0", size=84
        )
        color_ratio(substituted[3])
        self.play(
            ReplacementTransform(bound[:3], substituted[:3]),
            ReplacementTransform(bound[4:], substituted[5:]),
            FadeOut(bound[3], scale=0.2),
            FadeOut(transfer[:2]),
            ReplacementTransform(transfer[2:], substituted[3:5]),
            run_time=duration(0.72),
        )
        self.wait(duration(0.67))
        factored = first_law_line(
            r"\Bigl(",
            "1",
            "-",
            r"\frac{m}{\omega}",
            HORIZON_SPIN,
            r"\Bigr)",
            "dM",
            r"\geq",
            "0",
            size=80,
        )
        color_ratio(factored[3])
        self.play(
            Write(factored[0]),
            Write(factored[5]),
            ReplacementTransform(substituted[:2], factored[1:3]),
            ReplacementTransform(substituted[2:4], factored[3:5]),
            ReplacementTransform(substituted[4:], factored[6:]),
            run_time=duration(0.69),
        )
        self.wait(duration(1.1))
        return factored

    def amplification(self, factored):
        # A negative prefactor permits energy extraction. Zero flux also
        # satisfies the area inequality, so the strict loss is conditional.
        spin = first_law_line(
            "0<",
            r"\omega",
            "<",
            "m",
            HORIZON_SPIN,
            r"\quad\text{allows}\quad",
            "dM",
            "<0",
            size=60,
        ).shift(1.27 * DOWN)
        spin[1].set_color(GOLD)
        spin[3].set_color(TEAL)
        self.play(factored.animate.shift(1.15 * UP), run_time=duration(0.44))
        self.play(Write(spin[:5]), run_time=duration(0.55))
        self.play(Write(spin[5:]), run_time=duration(0.59))
        self.wait(duration(1.57))
        balance = first_law_line(
            r"E_{\rm out}", "-", r"E_{\rm in}", "=", "-", "dM", ">", "0", size=75
        )
        balance[0].set_color(GOLD)
        balance[2].set_color(BLUE_PALE)
        self.play(
            FadeOut(factored),
            FadeOut(spin[:6]),
            ReplacementTransform(spin[6:], balance[5:]),
            Write(balance[:5]),
            run_time=duration(0.9),
        )
        self.wait(duration(1.15))

        gain = MathTex(r"E_{\rm out}", ">", r"E_{\rm in}", font_size=79).shift(
            2.94 * UP
        )
        gain[0].set_color(GOLD)
        gain[2].set_color(BLUE_PALE)
        self.play(
            ReplacementTransform(balance[0], gain[0]),
            ReplacementTransform(balance[6], gain[1]),
            ReplacementTransform(balance[2], gain[2]),
            FadeOut(VGroup(balance[1], *balance[3:6], balance[7])),
            run_time=duration(0.75),
        )
        self.wave_shot(-6, 114, 4.73)
        self.wait(duration(1))


def color_ratio(fraction):
    fraction[0].set_color(TEAL)
    fraction[-1].set_color(GOLD)
