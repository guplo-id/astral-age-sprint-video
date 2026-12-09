#!/usr/bin/env python3
"""Astral Age Sprint — video generator.

Builds a 60-second vertical (720x1280, 24fps) 80s New Age space-magic
fantasy pilot, entirely procedurally: original characters, visuals and
audio. No borrowed footage, art, music, logos or characters.

Six 10-second shots, one continuous story: the hooded Starfarer crosses
a nebula ridge, a crystal bridge, a sigil gate and a chrome geometry
field, ascends on a pillar of light, and returns to the ridge holding a
new star.

Run:  python3 generate_video.py
Out:   video.mp4 (H.264 + AAC) and audio.wav next to this file.
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 720, 1280
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video.mp4")
AUDIO_WAV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio.wav")

rng = np.random.default_rng(1987)  # fixed seed: deterministic output

# ---------------------------------------------------------------- palette
INK = (8, 5, 18)          # near-black indigo
VIOLET = (88, 40, 160)
MAGENTA = (255, 93, 162)
CYAN = (89, 242, 255)
GOLD = (255, 209, 102)
WHITE = (255, 255, 255)
PALE = (196, 181, 253)


# ---------------------------------------------------------------- helpers
def vgrad(top, mid, bot):
    """Vertical gradient as a float32 HxWx3 array."""
    t = np.linspace(0, 1, H)
    top = np.array(top, dtype=np.float32)
    mid = np.array(mid, dtype=np.float32)
    bot = np.array(bot, dtype=np.float32)
    w = np.clip(t * 2, 0, 1)
    upper = top[None, :] * (1 - w[:, None]) + mid[None, :] * w[:, None]
    w2 = np.clip((t - 0.5) * 2, 0, 1)
    lower = mid[None, :] * (1 - w2[:, None]) + bot[None, :] * w2[:, None]
    g1 = np.where((t < 0.5)[:, None], upper, lower)  # (H, 3)
    return np.repeat(g1[:, None, :], W, axis=1)


def add_blob(img, cx, cy, r, color, alpha):
    """Add one soft radial glow blob to a float32 image (in place)."""
    x0, x1 = max(0, int(cx - r)), min(W, int(cx + r))
    y0, y1 = max(0, int(cy - r)), min(H, int(cy + r))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
    # normalised falloff: exactly 0 at the box edge, so no square seam
    g = np.clip((np.exp(-d2 * 2.2) - 0.1108) / 0.8892, 0, None) * alpha
    for c in range(3):
        img[y0:y1, x0:x1, c] += g * color[c]


def nebula(seed, top, mid, bot, blobs):
    """Procedural nebula sky: gradient + glow blobs + starfield."""
    r = np.random.default_rng(seed)
    img = vgrad(top, mid, bot)
    for _ in range(blobs):
        cx = r.uniform(0, W)
        cy = r.uniform(0, H * 0.85)
        rad = r.uniform(90, 320)
        col = r.choice([MAGENTA, VIOLET, CYAN, GOLD, (150, 60, 220)])
        add_blob(img, cx, cy, rad, col, r.uniform(0.05, 0.16))
    # starfield
    n = 420
    xs = r.uniform(0, W, n)
    ys = r.uniform(0, H, n)
    br = r.uniform(0.25, 1.0, n) ** 2
    for x, y, b in zip(xs, ys, br):
        xi, yi = int(x), int(y)
        if 0 <= xi < W and 0 <= yi < H:
            img[yi, xi] += np.array([255, 240, 255]) * b * 0.9
    # a few bright cross-flare stars
    for _ in range(14):
        x, y = r.uniform(30, W - 30), r.uniform(30, H - 30)
        s = r.uniform(6, 16)
        add_blob(img, x, y, s * 3, WHITE, 0.55)
        add_blob(img, x, y, s, WHITE, 0.9)
    return np.clip(img, 0, 255).astype(np.uint8)


def glow_layer(size):
    """A small transparent layer we draw glow shapes on, then blur+upscale."""
    return Image.new("RGBA", size, (0, 0, 0, 0))


def paste_glow(base, layer, blur=8, alpha=1.0):
    """Blur a glow layer, scale to full frame, composite additively."""
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    layer = layer.resize((W, H), Image.BILINEAR)
    if alpha != 1.0:
        a = layer.split()[3].point(lambda v: int(v * alpha))
        layer.putalpha(a)
    base.alpha_composite(layer)


def draw_traveller(dr, x, y, s, orb=CYAN, rim=CYAN, eyes=True):
    """The hooded Starfarer. (x, y) = feet. s = height in px.

    Same silhouette in every shot so the character is recognisable.
    """
    hem = 0.32 * s
    sh = 0.19 * s
    # cloak
    cloak = [
        (x - sh, y - 0.80 * s), (x + sh, y - 0.80 * s),
        (x + hem * 0.92, y - 0.42 * s), (x + hem, y - 0.08 * s),
        (x + hem * 0.55, y - 0.02 * s), (x + hem * 0.18, y - 0.06 * s),
        (x - hem * 0.15, y - 0.01 * s), (x - hem * 0.55, y - 0.05 * s),
        (x - hem, y - 0.10 * s), (x - hem * 0.94, y - 0.45 * s),
    ]
    dr.polygon(cloak, fill=(13, 9, 28, 255))
    # magenta hem line
    dr.line([(x - hem, y - 0.10 * s), (x - hem * 0.55, y - 0.05 * s),
             (x - hem * 0.15, y - 0.01 * s), (x + hem * 0.18, y - 0.06 * s),
             (x + hem * 0.55, y - 0.02 * s), (x + hem, y - 0.08 * s)],
            fill=(255, 93, 162, 220), width=max(2, int(s * 0.012)))
    # hood
    hr = 0.155 * s
    dr.ellipse([x - hr, y - 1.02 * s, x + hr, y - 0.71 * s], fill=(13, 9, 28, 255))
    # face shadow + glowing eyes
    dr.ellipse([x - hr * 0.62, y - 0.96 * s, x + hr * 0.62, y - 0.74 * s],
               fill=(4, 2, 10, 255))
    if eyes:
        er = max(2, int(s * 0.014))
        ey = y - 0.86 * s
        for ex in (x - hr * 0.28, x + hr * 0.28):
            dr.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(140, 240, 255, 255))
    # rim light on the cloak's lit edge
    dr.line([(x - sh, y - 0.80 * s), (x - hem * 0.94, y - 0.45 * s),
             (x - hem, y - 0.10 * s)], fill=rim + (200,), width=max(2, int(s * 0.014)))
    # staff + orb
    sx = x + 0.34 * s
    dr.line([(sx, y - 0.02 * s), (sx, y - 1.02 * s)], fill=(120, 90, 160, 255),
            width=max(3, int(s * 0.02)))
    return sx, y - 1.02 * s  # orb position


def draw_orb(dr, x, y, r, color):
    dr.ellipse([x - r, y - r, x + r, y + r], fill=color + (255,))
    dr.ellipse([x - r * 0.45, y - r * 0.45, x + r * 0.45, y + r * 0.45],
               fill=(255, 255, 255, 255))


def ridge(dr, y_base, amp, color=(17, 11, 36, 255), seed=5):
    """Dark ridge silhouette across the bottom of the frame."""
    r = np.random.default_rng(seed)
    xs = np.linspace(0, W, 9)
    top = [(float(x), y_base + float(r.uniform(-amp, amp))) for x in xs]
    pts = [(0, H)] + top + [(W, H)]
    dr.polygon(pts, fill=color)
    # faint violet rim light along the ridge top
    dr.line(top, fill=(120, 70, 190, 160), width=3)


def crystals(dr, y_base, xs, heights, color_a, color_b):
    """Faceted crystal shards rising from y_base."""
    for x, hgt, wdt in zip(xs, heights, [26, 34, 22, 30, 26]):
        x0, x1 = x - wdt, x + wdt
        tip = (x + wdt * 0.2, y_base - hgt)
        dr.polygon([(x0, y_base), tip, (x1, y_base)], fill=color_a)
        dr.polygon([(x, y_base), tip, (x1, y_base)], fill=color_b)
        dr.line([(x0, y_base), tip, (x1, y_base)], fill=(200, 240, 255, 200), width=2)


def sigil(dr, cx, cy, R, rot, color, width=4):
    """Glowing sigil: concentric rings, radial ticks, orbiting glyphs."""
    for rr, w in ((R, width), (R * 0.78, width - 1), (R * 0.55, width - 2)):
        dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=color + (230,), width=max(2, w))
    for k in range(24):
        a = rot + k * math.pi / 12
        x0 = cx + math.cos(a) * R * 0.86
        y0 = cy + math.sin(a) * R * 0.86
        x1 = cx + math.cos(a) * R * 0.97
        y1 = cy + math.sin(a) * R * 0.97
        dr.line([(x0, y0), (x1, y1)], fill=color + (200,), width=3)
    for k in range(8):  # orbiting diamond glyphs
        a = rot * 1.7 + k * math.pi / 4
        gx = cx + math.cos(a) * R * 0.66
        gy = cy + math.sin(a) * R * 0.66
        d = 9
        dr.polygon([(gx, gy - d), (gx + d, gy), (gx, gy + d), (gx - d, gy)],
                   outline=(255, 240, 180, 230), width=2)


def icosahedron_edges():
    t = (1 + math.sqrt(5)) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
         (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [(a / math.sqrt(1 + t * t), b / math.sqrt(1 + t * t), c / math.sqrt(1 + t * t))
         for a, b, c in v]
    e = set()
    for i in range(12):
        for j in range(i + 1, 12):
            d = sum((v[i][k] - v[j][k]) ** 2 for k in range(3)) ** 0.5
            if d < 1.15:
                e.add((i, j))
    return v, sorted(e)


ICO_V, ICO_E = icosahedron_edges()


def draw_chrome(dr, cx, cy, R, t, color=CYAN):
    """Rotating chrome wireframe icosahedron + halo torus rings."""
    ax, ay = t * 0.9, t * 1.3
    ca, sa = math.cos(ax), math.sin(ax)
    cb, sb = math.cos(ay), math.sin(ay)
    pts = []
    for x, y, z in ICO_V:
        x, y, z = x, y * ca - z * sa, y * sa + z * ca
        x, y, z = x * cb + z * sb, y, -x * sb + z * cb
        persp = 1.0 / (2.6 - z * 0.9)
        pts.append((cx + x * R * persp, cy + y * R * persp, z))
    for i, j in ICO_E:
        x0, y0, _ = pts[i]
        x1, y1, _ = pts[j]
        dr.line([(x0, y0), (x1, y1)], fill=color + (70,), width=7)
    for i, j in ICO_E:
        x0, y0, _ = pts[i]
        x1, y1, _ = pts[j]
        dr.line([(x0, y0), (x1, y1)], fill=(235, 250, 255, 235), width=2)
    for tilt in (0.5, -0.35):
        rx, ry = R * 1.55, R * 0.42
        dr.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                   outline=(255, 209, 102, 170), width=3)


def grid_floor(dr, vy, y0, y1, t, color=(89, 242, 255, 110)):
    """Synthwave perspective grid, scrolling toward the viewer."""
    for k in range(9):  # horizontal lines, accelerating
        f = ((k / 8.0 + t * 0.35) % 1.0) ** 2.2
        y = y0 + f * (y1 - y0)
        dr.line([(0, y), (W, y)], fill=color, width=2)
    for k in range(-6, 7):  # converging verticals
        x_top = vy + k * 46
        x_bot = vy + k * 190
        dr.line([(x_top, y0), (x_bot, y1)], fill=color, width=2)


# ---------------------------------------------------------------- precomputed art
SKY1 = nebula(11, (5, 3, 16), (26, 10, 54), (58, 16, 74), 26)
SKY2 = nebula(23, (4, 4, 20), (20, 12, 60), (70, 20, 80), 30)
SKY3 = nebula(37, (8, 4, 22), (34, 12, 62), (66, 18, 60), 24)
SKY4 = nebula(41, (4, 3, 18), (22, 10, 58), (52, 14, 70), 28)
SKY5 = nebula(53, (10, 5, 26), (40, 14, 66), (90, 34, 60), 26)
SKY6 = nebula(67, (14, 7, 30), (52, 18, 70), (110, 52, 66), 26)

PLANET = Image.new("RGBA", (560, 560), (0, 0, 0, 0))
_pd = ImageDraw.Draw(PLANET)
for i, (c, a) in enumerate([((214, 128, 190), 255), ((150, 90, 200), 255),
                            ((255, 190, 130), 235), ((120, 200, 255), 220),
                            ((240, 150, 200), 235), ((90, 60, 160), 255),
                            ((150, 100, 210), 240), ((95, 62, 150), 255)]):
    y0 = 130 + i * 46
    _pd.ellipse([60, y0, 500, y0 + 52], fill=c + (a,))
PLANET_MASK = Image.new("L", (560, 560), 0)
ImageDraw.Draw(PLANET_MASK).ellipse([60, 90, 500, 530], fill=255)
PLANET.putalpha(PLANET_MASK)
RING = Image.new("RGBA", (760, 200), (0, 0, 0, 0))
_rd = ImageDraw.Draw(RING)
_rd.ellipse([10, 20, 750, 180], outline=(255, 220, 170, 210), width=10)
_rd.ellipse([30, 42, 730, 158], outline=(160, 230, 255, 160), width=5)

VIGNETTE = np.zeros((H, W, 3), dtype=np.float32)
_yy, _xx = np.mgrid[0:H, 0:W]
_d = (((_xx - W / 2) / (W * 0.62)) ** 2 + ((_yy - H / 2) / (H * 0.62)) ** 2)
VIGNETTE = np.clip(1.0 - _d * 0.34, 0.55, 1.0)[..., None]

NOISE = rng.integers(0, 14, size=(H, W, 1)).astype(np.float32) - 7


def finish_frame(arr):
    """Vignette + grain, to uint8 RGB Image."""
    a = arr.astype(np.float32) * VIGNETTE + NOISE
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------- shots
def shot1(t, frame):
    """The Ridge — traveller walks in, planet + sigil ring overhead."""
    base = np.roll(SKY1, int(t * 26), axis=1).astype(np.float32)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    img.alpha_composite(PLANET, (150, 120))
    img.alpha_composite(RING.rotate(12, resample=Image.BICUBIC, expand=True), (60, 330))
    glow = glow_layer((240, 427))
    gd = ImageDraw.Draw(glow)
    sigil(gd, 120, 120, 62, t * 1.2, MAGENTA, 5)
    paste_glow(img, glow, blur=7)
    dr = ImageDraw.Draw(img)
    sigil(dr, 360, 360, 186, t * 1.2, (255, 150, 210), 4)
    ridge(dr, 1080, 26, seed=5)
    # traveller walks from right to centre, then raises staff
    x = 620 - 300 * min(1.0, t * 1.6)
    bob = math.sin(t * 22) * 4 * (1 - min(1.0, t * 1.6))
    sx, sy = draw_traveller(dr, x, 1096 + bob, 300)
    orb_r = 12 + 10 * max(0.0, (t - 0.72) / 0.28)
    draw_orb(dr, sx, sy, orb_r, CYAN if t < 0.72 else GOLD)
    glow2 = glow_layer((240, 427))
    gd2 = ImageDraw.Draw(glow2)
    gd2.ellipse([80 - 14, 60 - 14, 80 + 14, 60 + 14], fill=(255, 209, 102, 200))
    paste_glow(img, glow2, blur=6)
    return finish_frame(np.array(img.convert("RGB")))


def shot2(t, frame):
    """Crystal Bridge — crossing a glowing bridge over the nebula sea."""
    base = np.roll(SKY2, int(t * 18), axis=1).astype(np.float32)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    dr = ImageDraw.Draw(img)
    grid_floor(dr, W // 2, 880, H, t)
    glow = glow_layer((240, 427))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([120 - 30, 250 - 30, 120 + 30, 250 + 30], fill=(89, 242, 255, 160))
    paste_glow(img, glow, blur=9)
    # bridge planks converging to the horizon
    for k in range(12):
        f = (k / 11.0 + t * 0.12) % 1.0
        y = 900 + f * f * 380
        wdt = 30 + f * 260
        dr.line([(W // 2 - wdt, y), (W // 2 + wdt, y)], fill=(140, 220, 255, 150), width=3)
    xs = [60 + t * 40, 150 + t * 40, 250 + t * 40, 470 + t * 40, 560 + t * 40, 660 + t * 40]
    hs = [150 + 60 * math.sin(t * 3 + i) for i in range(6)]
    crystals(dr, 980, xs, hs, (120, 90, 220, 255), (200, 120, 230, 255))
    ridge(dr, 1120, 20, seed=9)
    x = 170 + t * 380
    sx, sy = draw_traveller(dr, x, 1010, 260, orb=(255, 209, 102))
    draw_orb(dr, sx, sy, 13, GOLD)
    return finish_frame(np.array(img.convert("RGB")))


def shot3(t, frame):
    """The Sigil Gate — traveller passes through the portal; violet to gold."""
    mix = min(1.0, max(0.0, (t - 0.42) / 0.3))
    base = (SKY3.astype(np.float32) * (1 - mix)
            + nebula(71, (16, 8, 30), (60, 30, 40), (120, 70, 40), 10).astype(np.float32) * mix)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    dr = ImageDraw.Draw(img)
    glow = glow_layer((240, 427))
    gd = ImageDraw.Draw(glow)
    sigil(gd, 120, 170, 95, -t * 0.9, GOLD if mix > 0.5 else MAGENTA, 6)
    gd.ellipse([120 - 42, 170 - 42, 120 + 42, 170 + 42],
               fill=(255, 215, 130, 120))  # soft light in the gate's heart
    paste_glow(img, glow, blur=10)
    sigil(dr, 360, 510, 285, -t * 0.9, (255, 209, 102) if mix > 0.5 else (255, 120, 200), 5)
    sigil(dr, 360, 510, 150, t * 1.4, (160, 240, 255), 4)
    ridge(dr, 1100, 22, seed=13)
    x = 200 + t * 320
    sx, sy = draw_traveller(dr, x, 1116, 290, orb=GOLD)
    draw_orb(dr, sx, sy, 14 + 8 * mix, GOLD)
    return finish_frame(np.array(img.convert("RGB")))


def shot4(t, frame):
    """Chrome Geometry — the traveller beneath the turning chrome star."""
    base = np.roll(SKY4, int(t * 12), axis=1).astype(np.float32)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    dr = ImageDraw.Draw(img)
    grid_floor(dr, W // 2, 980, H, t * 0.6, color=(255, 150, 210, 90))
    glow = glow_layer((240, 427))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([120 - 40, 130 - 40, 120 + 40, 120 + 40], fill=(89, 242, 255, 170))
    paste_glow(img, glow, blur=10)
    draw_chrome(dr, 360, 375, 268, t * 2.4)
    # light beams from the geometry down to the traveller
    for bx in (300, 360, 420):
        dr.line([(bx, 500), (bx + (bx - 360) * 0.4, 1080)], fill=(160, 235, 255, 50), width=7)
    ridge(dr, 1120, 18, seed=17)
    sx, sy = draw_traveller(dr, 360, 1136, 240, orb=CYAN)
    draw_orb(dr, sx, sy, 13, CYAN)
    return finish_frame(np.array(img.convert("RGB")))


def shot5(t, frame):
    """Ascension — the traveller rises on a pillar of light."""
    base = np.roll(SKY5, int(t * 30), axis=1).astype(np.float32)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    dr = ImageDraw.Draw(img)
    # streaking stars
    for k in range(26):
        yy = ((k * 97 + t * 900) % 1300) - 10
        xx = (k * 173) % W
        ln = 30 + (k % 5) * 14
        dr.line([(xx, yy), (xx, yy + ln)], fill=(220, 240, 255, 150), width=2)
    # pillar of light: soft-edged, drawn on the glow layer so it blooms
    pillar = glow_layer((240, 427))
    pd = ImageDraw.Draw(pillar)
    for wdt, al in ((52, 30), (32, 48), (14, 80)):
        pd.polygon([(120 - wdt, 427), (120 + wdt, 427), (120 + wdt * 0.32, 100),
                    (120 - wdt * 0.32, 100)], fill=(255, 220, 150, al))
    paste_glow(img, pillar, blur=7)
    glow = glow_layer((240, 427))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([120 - 46, 200 - 46, 120 + 46, 120 + 46], fill=(255, 209, 102, 190))
    paste_glow(img, glow, blur=10)
    sigil(dr, 360, 600, 120, t * 2.0, GOLD, 4)
    y = 1080 - t * 330
    sx, sy = draw_traveller(dr, 360, y, 280, orb=GOLD)
    draw_orb(dr, sx, sy, 16, GOLD)
    ridge(dr, 1180, 16, seed=21)
    return finish_frame(np.array(img.convert("RGB")))


def shot6(t, frame):
    """Return — the ridge again, the traveller holding a new star."""
    base = np.roll(SKY6, int(t * 10), axis=1).astype(np.float32)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    img.alpha_composite(PLANET, (150, 100))
    img.alpha_composite(RING.rotate(-8, resample=Image.BICUBIC, expand=True), (60, 310))
    dr = ImageDraw.Draw(img)
    glow = glow_layer((240, 427))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([120 - 60, 110 - 60, 120 + 60, 120 + 60], fill=(255, 209, 102, 200))
    sigil(gd, 120, 300, 70, t * 1.0, GOLD, 5)
    paste_glow(img, glow, blur=9)
    sigil(dr, 360, 900, 210, t * 1.0, (255, 190, 120), 4)
    ridge(dr, 1080, 26, seed=5)
    # traveller centre frame, holding the star high
    sx, sy = draw_traveller(dr, 360, 1096, 310, orb=GOLD)
    draw_orb(dr, sx, sy, 20 + 6 * math.sin(t * 6), GOLD)
    # the new star, held above the staff
    draw_orb(dr, 360 + 100, 700 - t * 30, 34, (255, 240, 180))
    glow2 = glow_layer((240, 427))
    gd2 = ImageDraw.Draw(glow2)
    gd2.ellipse([155 - 34, 195 - 34, 155 + 34, 195 + 34], fill=(255, 240, 180, 255))
    paste_glow(img, glow2, blur=8)
    return finish_frame(np.array(img.convert("RGB")))


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6]
SHOT_LEN = DUR / len(SHOTS)


def render_frame(i):
    sec = i / FPS
    k = min(len(SHOTS) - 1, int(sec // SHOT_LEN))
    t = (sec - k * SHOT_LEN) / SHOT_LEN
    img = SHOTS[k](t, i)
    # gentle zoom on the bookend shots
    if k in (0, 5):
        z = 1.0 + 0.05 * t
        w2, h2 = int(W * z), int(H * z)
        big = img.resize((w2, h2), Image.BILINEAR)
        x0, y0 = (w2 - W) // 2, (h2 - H) // 2
        img = big.crop((x0, y0, x0 + W, y0 + H))
    return img


# ---------------------------------------------------------------- audio
def note_freq(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def make_audio():
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n) / sr
    out = np.zeros(n, dtype=np.float64)
    # chord pads: Am9 - Fmaj7 - Cmaj7 - Em7, one per 15 s
    chords = [[57, 60, 64, 71], [53, 57, 60, 64], [48, 55, 59, 62], [52, 55, 59, 62]]
    for ci, chord in enumerate(chords):
        s0, s1 = int(ci * 15 * sr), int(min(DUR, (ci + 1) * 15 + 2) * sr)
        seg = np.zeros(s1 - s0)
        tt = np.arange(s1 - s0) / sr
        for m in chord:
            f = note_freq(m)
            for det in (-0.15, 0.0, 0.15):
                seg += np.sin(2 * np.pi * f * (1 + det / 100) * tt + det) * 0.16
            seg += np.sin(2 * np.pi * f / 2 * tt) * 0.10
        env = np.minimum(1.0, tt / 3.0) * np.minimum(1.0, (len(tt) / sr - tt) / 3.0)
        out[s0:s1] += seg * env * 0.5
    # pentatonic arpeggio, dreamy echo
    penta = [69, 72, 74, 76, 79, 81, 84, 86, 88]
    arp = np.zeros(n)
    step = 0.375
    for k in range(int(DUR / step)):
        m = penta[(k * 2 + (k // 7)) % len(penta)]
        f = note_freq(m)
        st = int(k * step * sr)
        ln = int(1.4 * sr)
        if st + ln > n:
            ln = n - st
        tt = np.arange(ln) / sr
        arp[st:st + ln] += (np.sin(2 * np.pi * f * tt)
                            + 0.4 * np.sin(2 * np.pi * f * 2 * tt)) * np.exp(-tt * 2.6) * 0.22
    echo = np.zeros(n)
    for dly, g in ((0.28, 0.35), (0.56, 0.18)):
        d = int(dly * sr)
        echo[d:] += arp[:-d] * g
    out += arp + echo
    # soft sub bass on each chord root
    for ci, chord in enumerate(chords):
        s0 = int(ci * 15 * sr)
        ln = int(15 * sr)
        tt = np.arange(ln) / sr
        out[s0:s0 + ln] += np.sin(2 * np.pi * note_freq(chord[0] - 12) * tt) * 0.10
    # gentle wind: smoothed noise, very low
    wind = np.cumsum(rng.standard_normal(n))
    wind = np.convolve(wind, np.ones(4000) / 4000, mode="same")
    wind /= np.max(np.abs(wind)) + 1e-9
    out += wind * 0.03
    # fades + normalise
    fade = np.minimum(1.0, np.arange(n) / (2 * sr)) * np.minimum(1.0, (n - np.arange(n)) / (2 * sr))
    out *= fade
    out /= np.max(np.abs(out)) + 1e-9
    out *= 0.55
    stereo = np.stack([out, out * 0.97], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(AUDIO_WAV, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return AUDIO_WAV


# ---------------------------------------------------------------- main
def main():
    make_audio()
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-",
           "-i", AUDIO_WAV,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "medium",
           "-c:a", "aac", "-b:a", "160k", "-shortest", OUT]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(NFRAMES):
        img = render_frame(i)
        try:
            proc.stdin.write(img.tobytes())
        except BrokenPipeError:
            break
        if (i + 1) % 240 == 0:
            print(f"frame {i + 1}/{NFRAMES} ({(i + 1) / FPS:.0f}s)", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        print("ffmpeg failed", rc, file=sys.stderr)
        sys.exit(1)
    print(OUT)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
