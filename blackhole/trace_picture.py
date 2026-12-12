"""Manim CE adaptation of TracePicture in 3b1b's 2016 Brachistochrone video.

Reference: https://github.com/3b1b/videos/blob/master/_2016/brachistochrone/drawing_images.py
"""

import cv2
import numpy as np
from manim import RIGHT, UP, Camera, ImageMobject, Scene, UpdateFromAlphaFunc, linear

from blackhole.creatures import PsiCreature


def trace_picture(picture: ImageMobject, seed=3):
    """Draw connected edge fragments, then fill in the image in raster order."""
    source = picture.get_pixel_array().copy()
    rgb = source[:, :, :3]
    blurred = cv2.GaussianBlur(rgb, (5, 5), 6)
    edges = cv2.Canny(blurred, 50, 100)

    # Shuffle whole regions, retaining scan order within each one. Store only
    # the coordinates of the edge pixels, not a complete bitmap per region.
    count, regions = cv2.connectedComponents(edges)
    y, x = np.nonzero(edges)
    ranks = np.random.default_rng(seed).permutation(count)
    order = np.argsort(ranks[regions[y, x]], kind="stable")
    y, x = y[order], x[order]

    # Sample the brighter side of an edge so dark outlines read against black.
    kernel = np.ones((3, 3), np.uint8)
    # A single pixel already spans several screen pixels on small scans.
    thicken = min(edges.shape) >= 480
    ink = cv2.dilate(rgb, kernel)
    delay = np.linspace(0, 0.12, len(rgb))[:, None]
    mask = np.zeros(edges.shape, dtype=np.uint8)

    def draw(mob, alpha):
        pixels = mob.get_pixel_array()
        if alpha >= 1:
            pixels[:] = source
            return

        mask.fill(0)
        end = round(alpha * len(x))
        mask[y[:end], x[:end]] = 255
        stroke = cv2.dilate(mask, kernel) if thicken else mask
        # TracePicture starts its delayed full-image fade at 70%.
        fill = np.clip((alpha - 0.7 - delay) / 0.18, 0, 1)
        fill = fill * fill * (3 - 2 * fill)
        pixels[:, :, :3] = rgb
        rows, cols = np.nonzero(stroke)
        weight = fill[rows]
        pixels[rows, cols, :3] = (
            ink[rows, cols] * (1 - weight) + rgb[rows, cols] * weight
        )
        pixels[:, :, 3] = np.maximum(stroke, fill * source[:, :, 3])

    return UpdateFromAlphaFunc(picture, draw, rate_func=linear)


class TracePsi(Scene):
    """Standalone test of the trace and final fill on a rendered Psi."""

    def construct(self):
        psi = PsiCreature().curious(4 * RIGHT + 2 * UP).scale_to_fit_height(5.6)
        camera = Camera(
            pixel_width=640, pixel_height=640, frame_width=7, frame_height=7
        )
        camera.capture_mobjects([psi])
        picture = ImageMobject(camera.pixel_array).scale_to_fit_height(7)
        self.play(trace_picture(picture), run_time=4.5)
        self.wait(1)
