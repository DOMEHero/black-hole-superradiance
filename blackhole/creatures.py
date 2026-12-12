"""Screen-space actors for the mathematical scenes."""

import numpy as np
from manim import (
    BLACK,
    DEGREES,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Circle,
    Ellipse,
    Tex,
    VGroup,
    VMobject,
    there_and_back,
)

from .theme import BLUE, INK


def _outline(start, *curves, color=BLUE):
    """A closed silhouette specified by cubic handles and endpoints."""
    path = VMobject(fill_color=color, fill_opacity=1, stroke_width=0)
    path.start_new_path([*start, 0])
    for handle1, handle2, end in curves:
        path.add_cubic_bezier_curve_to([*handle1, 0], [*handle2, 0], [*end, 0])
    path.close_path()
    return path


def _eye():
    white = Ellipse(
        width=0.40,
        height=0.49,
        fill_opacity=1,
        fill_color=INK,
        stroke_color="#16354D",
        stroke_width=1.6,
    )
    iris = Circle(radius=0.116, fill_color="#071327", fill_opacity=1, stroke_width=0)
    glint = Circle(radius=0.037, fill_color=INK, fill_opacity=1, stroke_width=0)
    glint.shift(0.041 * (UP + LEFT))
    return VGroup(white, VGroup(iris, glint))


class PsiCreature(VGroup):
    """The two arcs of ψ are independently articulated at the foot of its bowl."""

    def __init__(self):
        self.left_arm = _outline(
            (0.03, -0.14),
            ((-0.67, -0.13), (-0.29, 0.55), (-0.74, 0.56)),
            ((-0.91, 0.57), (-0.91, 0.40), (-0.79, 0.36)),
            ((-0.60, 0.29), (-0.86, -0.39), (-0.04, -0.40)),
        )
        self.right_arm = _outline(
            (-0.05, -0.40),
            ((0.61, -0.41), (0.65, 0.10), (0.78, 0.43)),
            ((0.86, 0.64), (0.61, 0.70), (0.55, 0.50)),
            ((0.46, 0.18), (0.51, -0.13), (-0.04, -0.14)),
        )
        self.stem = _outline(
            (-0.19, -0.87),
            ((-0.08, -0.28), (-0.11, 0.29), (0.03, 0.79)),
            ((0.08, 0.97), (0.32, 0.92), (0.27, 0.73)),
            ((0.14, 0.21), (0.15, -0.32), (0.04, -0.88)),
            ((0.01, -1.04), (-0.23, -1.02), (-0.19, -0.87)),
        )
        self.eyes = VGroup(
            _eye().shift(0.16 * LEFT + 0.25 * UP),
            _eye().shift(0.24 * RIGHT + 0.28 * UP),
        )
        self.mouth = Ellipse(
            width=0.105, height=0.125, fill_color=BLACK, fill_opacity=0, stroke_width=0
        ).shift(0.25 * DOWN)
        super().__init__(
            self.left_arm, self.right_arm, self.stem, self.eyes, self.mouth
        )

    def look_at(self, target):
        for white, pupil in self.eyes:
            direction = target - white.get_center()
            offset = direction / max(np.linalg.norm(direction), 1e-6)
            pupil.move_to(white.get_center() + 0.18 * white.width * offset)
        return self

    def blink(self):
        return self.eyes.animate(rate_func=there_and_back).stretch(0.06, 1)

    def tilt(self, angle):
        return self.rotate(angle, about_point=self.eyes.get_center())

    def raise_arm(self):
        self.right_arm.stretch(1.3, 1, about_point=self.mouth.get_center())
        return self

    def curious(self, target):
        self.tilt(-8 * DEGREES)
        self.raise_arm()
        self.eyes[1].scale(1.08)
        self.mouth.set_fill(opacity=1)
        return self.look_at(target)


def side_speech_outline():
    """A hand-drawn balloon for a speaker on the left of the frame."""
    return _outline(
        (-3.27, -0.16),
        ((-2.90, -0.20), (-2.70, -0.16), (-2.51, -0.03)),
        ((-2.59, 0.83), (-1.75, 1.04), (-0.10, 1.06)),
        ((1.61, 1.08), (2.57, 0.96), (2.55, 0.02)),
        ((2.53, -0.91), (1.76, -1.07), (0.13, -1.05)),
        ((-1.41, -1.04), (-2.14, -1.02), (-2.42, -0.42)),
        ((-2.72, -0.44), (-3.02, -0.33), (-3.27, -0.16)),
        color=BLACK,
    ).set_stroke(INK, width=2.1)


def question_bubble():
    """A continuous ink contour with its tail pointing down toward Psi."""
    outline = _outline(
        (-1.52, -1.02),
        ((-1.26, -0.92), (-1.23, -0.79), (-1.22, -0.69)),
        ((-1.99, -0.63), (-2.33, -0.52), (-2.35, -0.02)),
        ((-2.39, 0.67), (-1.71, 0.79), (-0.27, 0.79)),
        ((1.43, 0.83), (2.35, 0.74), (2.36, 0.04)),
        ((2.38, -0.70), (1.59, -0.80), (-0.83, -0.72)),
        ((-0.99, -0.95), (-1.21, -1.01), (-1.52, -1.02)),
        color=BLACK,
    ).set_stroke(INK, width=2.1)
    words = Tex(r"What happens when\\a black hole rotates?", font_size=40)
    words.scale_to_fit_width(3.91)
    return VGroup(outline, words)
