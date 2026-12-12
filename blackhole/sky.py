"""Procedural, ray-traced sky seen around a Schwarzschild shadow.

Because a non-rotating hole is spherically symmetric, the lensing map is
axisymmetric.  We integrate the photon orbit once per image radius and then
apply the result to every pixel, which is both fast and high resolution.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .geodesics import B_CRIT, RS, lensing_angles

CAM_R = 30.0  # camera distance in units of M
FOV_V_DEG = 45.0
IMG_W, IMG_H = 1920, 1080
SKY_W, SKY_H = 2048, 1024


def _focal_px(height: int = IMG_H) -> float:
    return (height / 2.0) / np.tan(np.deg2rad(FOV_V_DEG) / 2.0)


def shadow_radius_fraction() -> float:
    """Apparent shadow radius as a fraction of the half-frame height."""
    sin_psi = B_CRIT * np.sqrt(1.0 - RS / CAM_R) / CAM_R
    return float(np.tan(np.arcsin(sin_psi)) / np.tan(np.deg2rad(FOV_V_DEG) / 2.0))


def _smooth_noise(rng, width: int, height: int, cells: int = 10, blur: float = 2.0):
    sw, sh = max(2, width // cells), max(2, height // cells)
    small = (rng.random((sh, sw)) * 255).astype(np.uint8)
    im = Image.fromarray(small, mode="L").resize((width, height), Image.BICUBIC)
    im = im.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(im, dtype=np.float32) / 255.0


def _stamp(img: np.ndarray, x: float, y: float, sigma: float, amp: float, color):
    """Add one periodic Gaussian star to an equirectangular map."""
    h, w, _ = img.shape
    rad = max(1, int(np.ceil(4.0 * sigma)))
    offsets = np.arange(-rad, rad + 1)
    gx = np.exp(-0.5 * (offsets / sigma) ** 2)
    gy = np.exp(-0.5 * (offsets / sigma) ** 2)

    yi = int(round(y)) + offsets
    y_mask = (yi >= 0) & (yi < h)
    if not np.any(y_mask):
        return
    xi = (int(round(x)) + offsets) % w

    patch = amp * np.outer(gy[y_mask], gx)
    img[np.ix_(yi[y_mask], xi)] += patch[..., None] * np.asarray(color, dtype=np.float32)


def make_sky_map(seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SKY_H, 0:SKY_W].astype(np.float32)
    lon = (xx + 0.5) / SKY_W * 2.0 * np.pi - np.pi
    lat = np.pi / 2.0 - (yy + 0.5) / SKY_H * np.pi

    nx = np.cos(lat) * np.cos(lon)
    ny = np.cos(lat) * np.sin(lon)
    nz = np.sin(lat)

    # A faint, cool galactic band: enough structure for lensing to reveal,
    # but still clean and dark like a 3b1b frame.
    band = np.exp(-((0.33 * nx + 0.16 * ny + 0.93 * nz) / 0.17) ** 2)
    cloud = 0.55 * _smooth_noise(rng, SKY_W, SKY_H, 7, 3.0)
    cloud += 0.45 * _smooth_noise(rng, SKY_W, SKY_H, 22, 1.2)
    cloud = np.clip(cloud, 0, 1) ** 1.6
    core = np.exp(-(
        (nx - 0.55) ** 2 + (ny + 0.25) ** 2 + (nz + 0.35) ** 2
    ) / 0.20)

    img = np.zeros((SKY_H, SKY_W, 3), dtype=np.float32)
    img += (0.14 * band * cloud)[..., None] * np.array([0.34, 0.50, 0.72], np.float32)
    img += (0.07 * core * band)[..., None] * np.array([0.78, 0.60, 0.40], np.float32)
    img += 0.006

    n_stars = 3400
    lon_s = rng.uniform(-np.pi, np.pi, n_stars)
    lat_s = np.arcsin(rng.uniform(-1.0, 1.0, n_stars))
    xs = (lon_s + np.pi) / (2.0 * np.pi) * SKY_W
    ys = (np.pi / 2.0 - lat_s) / np.pi * SKY_H

    amp = 0.025 + 0.95 * rng.random(n_stars) ** 4.0
    sigma = 0.65 + 1.65 * rng.random(n_stars) ** 1.8

    palette = np.array([
        [1.00, 1.00, 1.00],
        [0.78, 0.87, 1.00],
        [1.00, 0.90, 0.74],
        [0.64, 0.78, 1.00],
        [1.00, 0.98, 0.92],
    ], dtype=np.float32)
    colors = palette[rng.choice(len(palette), size=n_stars, p=[0.32, 0.26, 0.18, 0.12, 0.12])]

    for x, y, a, s, c in zip(xs, ys, amp, sigma, colors):
        _stamp(img, x, y, s, a, c)
        if a > 0.22:  # soft bloom around the brighter stars
            _stamp(img, x, y, s * 3.4, a * 0.075, c)

    # A handful of brighter anchor stars for the lensed arcs.
    for _ in range(55):
        x, y = rng.uniform(0, SKY_W), rng.uniform(0, SKY_H)
        c = palette[rng.integers(0, len(palette))]
        a = rng.uniform(0.55, 1.0)
        s = rng.uniform(1.1, 2.4)
        _stamp(img, x, y, s, a, c)
        _stamp(img, x, y, s * 4.0, a * 0.07, c)

    return np.clip(img, 0.0, 1.0)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    wx = (x - x0).astype(np.float32)[..., None]
    wy = (y - y0).astype(np.float32)[..., None]
    x0 %= w
    x1 = (x0 + 1) % w
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (1 - wx) * (1 - wy) * c00 + wx * (1 - wy) * c10 + \
           (1 - wx) * wy * c01 + wx * wy * c11


def make_lensed_sky(seed: int = 11) -> np.ndarray:
    sky = make_sky_map(seed)
    f = _focal_px()
    half_h = IMG_H / 2.0
    r_shadow = shadow_radius_fraction() * half_h

    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    x = xx + 0.5 - IMG_W / 2.0
    y = half_h - (yy + 0.5)
    r_px = np.hypot(x, y)
    phi = np.arctan2(y, x)

    psi = np.arctan(r_px / f)
    b = CAM_R * np.sin(psi) / np.sqrt(1.0 - RS / CAM_R)

    # Compute the lensing transfer function on a fine radial grid.
    r_corner = float(np.hypot(IMG_W / 2.0, IMG_H / 2.0))
    r_grid = np.arange(max(1.0, r_shadow - 3.0), r_corner + 1.0, 0.5)
    psi_grid = np.arctan(r_grid / f)
    b_grid = CAM_R * np.sin(psi_grid) / np.sqrt(1.0 - RS / CAM_R)
    theta_grid = lensing_angles(b_grid)

    good = np.isfinite(theta_grid)
    if not np.any(good):
        raise RuntimeError("lensing integration failed to produce any escaping rays")
    r_good = r_grid[good]
    theta_good = theta_grid[good]

    theta = np.interp(r_px, r_good, theta_good, left=np.nan, right=theta_good[-1])

    # Direction of the sky point that reaches each pixel, in camera coordinates.
    sin_t = np.sin(theta)
    n_x = sin_t * np.cos(phi)
    n_y = sin_t * np.sin(phi)
    n_z = np.cos(theta)

    lon = np.arctan2(n_y, n_x)
    lat = np.arcsin(np.clip(n_z, -1.0, 1.0))
    sx = (lon + np.pi) / (2.0 * np.pi) * SKY_W - 0.5
    sy = (np.pi / 2.0 - lat) / np.pi * SKY_H - 0.5

    out = np.zeros((IMG_H, IMG_W, 3), dtype=np.float32)
    finite = np.isfinite(theta)
    out[finite] = _bilinear(sky, sx[finite], sy[finite])

    # A one-pixel soft edge keeps the shadow from looking like a jagged
    # polygon when the image is upscaled.
    edge = np.clip((r_px - r_shadow) / 1.5, 0.0, 1.0)
    out *= edge[..., None]

    return np.clip(out, 0.0, 1.0)


def ensure_lensed_sky(force: bool = False) -> Path:
    out_dir = Path(__file__).resolve().parent.parent / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "lensed_sky.png"
    if path.exists() and not force:
        return path

    started = time.perf_counter()
    img = make_lensed_sky()
    Image.fromarray((img * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(path)
    print(f"lensed sky: {path} ({time.perf_counter() - started:.1f}s)")
    return path


if __name__ == "__main__":
    ensure_lensed_sky(force=True)
