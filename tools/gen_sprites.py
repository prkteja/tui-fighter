#!/usr/bin/env python3
"""Generate the original fighter's sprites in the 30-row shaded half-block format.

The character is drawn procedurally from a 2D skeleton (2-bone IK for arms and
legs), shaded, rasterised at a fixed scale (standing height = 30 terminal rows,
1 px = 1 column, 2 px = 1 row) and converted with the shaded half-block mapping:

    top only -> '▀', bottom only -> '▄', both -> '░▒▓█' by luminance.

Alongside each glyph grid we emit a "class" grid (skin / vest / pants / ...)
so the renderer can colour each player differently.

Output: assets/fighter.sprites  (+ prints hitbox extents for moves.rs)

    python3 tools/gen_sprites.py [--preview]
"""

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "fighter.sprites"

SS = 8  # supersampling
XMIN, XMAX = -56, 60  # px, relative to anchor (ground under pelvis)
YMIN, YMAX = -2, 82
UNITS_PER_PX = 500 / 60  # sim STAND_H (500 units) == 60 px == 30 rows

# class ids
SKIN, VEST, PANTS, HAIR, ACCENT, DETAIL, GLOW, CORE, SPARK = range(1, 10)

PAL = {
    SKIN: ((168, 122, 96), (236, 202, 172)),
    VEST: ((78, 78, 94), (156, 156, 176)),
    PANTS: ((58, 58, 70), (118, 118, 134)),
    HAIR: ((18, 18, 22), (52, 52, 58)),
    ACCENT: ((70, 64, 58), (196, 190, 180)),
    DETAIL: ((10, 10, 10), (10, 10, 10)),
    GLOW: ((120, 160, 210), (190, 220, 255)),
    CORE: ((235, 245, 255), (255, 255, 255)),
    SPARK: ((200, 200, 160), (255, 255, 230)),
}

L_THIGH, L_SHIN, L_FOOT = 13.5, 13.0, 5.5
L_TORSO, L_NECK, HEAD_R = 17.0, 2.4, 4.4
L_UARM, L_FARM = 10.0, 9.5


def v(x, y):
    return (float(x), float(y))


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def mul(a, s):
    return (a[0] * s, a[1] * s)


def length(a):
    return math.hypot(a[0], a[1])


def dir_deg(theta):
    """Unit vector for a lean angle: 0 = up, +90 = forward (+x)."""
    t = math.radians(theta)
    return (math.sin(t), math.cos(t))


def rot(p, theta):
    """Rotate head-local coords (x fwd, y up) by lean angle theta."""
    t = math.radians(theta)
    c, s = math.cos(t), math.sin(t)
    return (p[0] * c + p[1] * s, -p[0] * s + p[1] * c)


def ik(root, target, a, b, sign):
    """2-bone IK; returns (joint, end). sign=+1 bends counter-clockwise."""
    d = sub(target, root)
    dist = max(min(length(d), a + b - 1e-3), abs(a - b) + 1e-3)
    base = math.atan2(d[1], d[0])
    cos_a = (a * a + dist * dist - b * b) / (2 * a * dist)
    alpha = math.acos(max(-1.0, min(1.0, cos_a)))
    ang = base + sign * alpha
    joint = add(root, (a * math.cos(ang), a * math.sin(ang)))
    end = add(root, (dist * math.cos(base), dist * math.sin(base)))
    return joint, end


class Canvas:
    def __init__(self, k=1.0):
        w, h = (XMAX - XMIN) * SS, (YMAX - YMIN) * SS
        self.img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        self.cls = Image.new("L", (w, h), 0)
        self.d = ImageDraw.Draw(self.img)
        self.c = ImageDraw.Draw(self.cls)
        self.k = k

    def P(self, p):
        return ((p[0] * self.k - XMIN) * SS, (YMAX - p[1] * self.k) * SS)

    def seg(self, a, b, w, cl, far=False, shade=True):
        lo, hi = PAL[cl]
        if far:
            lo, hi = tuple(int(x * 0.62) for x in lo), tuple(int(x * 0.62) for x in hi)
        self._seg(a, b, w, lo, cl)
        if shade:
            off = (0.0, w * 0.2)
            self._seg(add(a, off), add(b, off), w * 0.5, hi, cl)

    def _seg(self, a, b, w, col, cl):
        pa, pb = self.P(a), self.P(b)
        ww = max(1, int(w * self.k * SS))
        r = ww / 2
        for dr, im in ((self.d, col + (255,)), (self.c, cl)):
            dr.line([pa, pb], fill=im, width=ww)
            dr.ellipse([pa[0] - r, pa[1] - r, pa[0] + r, pa[1] + r], fill=im)
            dr.ellipse([pb[0] - r, pb[1] - r, pb[0] + r, pb[1] + r], fill=im)

    def circle(self, c, r, cl, far=False, shade=True):
        lo, hi = PAL[cl]
        if far:
            lo, hi = tuple(int(x * 0.62) for x in lo), tuple(int(x * 0.62) for x in hi)
        self._circle(c, r, lo, cl)
        if shade:
            self._circle(add(c, (r * 0.15, r * 0.25)), r * 0.62, hi, cl)

    def _circle(self, c, r, col, cl):
        p = self.P(c)
        rr = r * self.k * SS
        box = [p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr]
        self.d.ellipse(box, fill=col + (255,))
        self.c.ellipse(box, fill=cl)

    def poly(self, pts, cl, shade_pts=None, far=False):
        lo, hi = PAL[cl]
        if far:
            lo, hi = tuple(int(x * 0.62) for x in lo), tuple(int(x * 0.62) for x in hi)
        pp = [self.P(p) for p in pts]
        self.d.polygon(pp, fill=lo + (255,))
        self.c.polygon(pp, fill=cl)
        if shade_pts:
            sp = [self.P(p) for p in shade_pts]
            self.d.polygon(sp, fill=hi + (255,))
            self.c.polygon(sp, fill=cl)


# ---------------------------------------------------------------------------
# Character
# ---------------------------------------------------------------------------

DEFAULT = dict(
    pelvis=(0, 24),
    lean=10,
    tilt=0,
    near_fist=(6, 4),  # relative to shoulder
    far_fist=(11, -1),
    near_elbow=-1,
    far_elbow=-1,
    near_ankle=(-9, 1.2),  # absolute
    far_ankle=(10, 1.2),
    near_foot="flat",
    far_foot="flat",
    hands="fist",
    tails=(-6, -7),
)


def skeleton(pose):
    p = dict(DEFAULT)
    p.update(pose)
    P = v(*p["pelvis"])
    up = dir_deg(p["lean"])
    n = (up[1], -up[0])  # forward-perpendicular to the spine
    S = add(P, mul(up, L_TORSO))
    H = add(S, mul(dir_deg(p["lean"] + p["tilt"]), L_NECK + HEAD_R))
    sk = dict(P=P, S=S, H=H, up=up, n=n, p=p)
    for side in ("near", "far"):
        hip = add(P, mul(n, -0.6 if side == "near" else 0.6))
        knee, ankle = ik(hip, v(*p[side + "_ankle"]), L_THIGH, L_SHIN, +1)
        if p[side + "_foot"] == "flat":
            toe = add(ankle, (L_FOOT, -0.6))
        else:  # pointed along the shin
            dvec = sub(ankle, knee)
            toe = add(ankle, mul(dvec, L_FOOT / max(length(dvec), 1e-6)))
        sh = add(S, mul(n, -1.0 if side == "near" else 1.0))
        elbow, wrist = ik(sh, add(S, v(*p[side + "_fist"])), L_UARM, L_FARM, p[side + "_elbow"])
        sk[side] = dict(hip=hip, knee=knee, ankle=ankle, toe=toe, sh=sh, elbow=elbow, wrist=wrist)
    return sk


def draw_leg(cv, L, far):
    cv.seg(L["hip"], L["knee"], 7.2, PANTS, far)
    wrap_start = add(L["knee"], mul(sub(L["ankle"], L["knee"]), 0.68))
    cv.seg(L["knee"], wrap_start, 6.0, PANTS, far)
    cv.seg(wrap_start, L["ankle"], 4.4, ACCENT, far)
    cv.seg(L["ankle"], L["toe"], 3.0, SKIN, far)


def draw_arm(cv, A, far, hands):
    cv.seg(A["sh"], A["elbow"], 4.6, SKIN, far)
    mid = add(A["elbow"], mul(sub(A["wrist"], A["elbow"]), 0.45))
    cv.seg(A["elbow"], mid, 4.0, SKIN, far)
    cv.seg(mid, A["wrist"], 4.3, ACCENT, far)
    if hands == "palm":
        cv.circle(A["wrist"], 3.1, SKIN, far)
    else:
        cv.circle(A["wrist"], 2.8, ACCENT, far)


def draw_fighter(cv, pose):
    sk = skeleton(pose)
    p, P, S, H, up, n = sk["p"], sk["P"], sk["S"], sk["H"], sk["up"], sk["n"]
    lean = p["lean"] + p["tilt"]

    # sash tails (behind everything)
    root = add(add(P, mul(up, 2.2)), mul(n, -3.8))
    t = v(*p["tails"])
    cv.seg(root, add(root, t), 2.2, ACCENT, far=True, shade=False)
    cv.seg(root, add(root, add(t, (1.5, -1.5))), 2.0, ACCENT, far=True, shade=False)

    draw_leg(cv, sk["far"], True)
    draw_arm(cv, sk["far"], True, p["hands"])

    # torso (vest) with a skin V at the chest
    tp = [add(S, mul(n, 5.4)), add(S, mul(n, -5.0)), add(P, mul(n, -4.4)), add(P, mul(n, 4.4))]
    hl = [add(S, mul(n, 3.6)), add(S, mul(n, -1.5)), add(P, mul(n, 0.5)), add(P, mul(n, 3.0))]
    cv.circle(add(S, mul(n, 2.6)), 3.4, VEST, shade=False)
    cv.circle(add(S, mul(n, -2.6)), 3.4, VEST, shade=False)
    cv.poly(tp, VEST, hl)
    chest = [add(S, mul(n, 4.6)), add(S, mul(n, 1.4)), add(add(S, mul(up, -8.0)), mul(n, 3.6))]
    cv.poly(chest, SKIN)
    # neck
    cv.seg(S, add(S, mul(dir_deg(lean), L_NECK + 1.0)), 3.4, SKIN)
    # hips + sash band
    cv.circle(P, 5.0, PANTS)
    band = [
        add(add(P, mul(up, 1.0)), mul(n, 4.9)),
        add(add(P, mul(up, 1.0)), mul(n, -4.9)),
        add(add(P, mul(up, 3.6)), mul(n, -4.7)),
        add(add(P, mul(up, 3.6)), mul(n, 4.7)),
    ]
    cv.poly(band, ACCENT)

    draw_leg(cv, sk["near"], False)

    # head: skin, swept-back spiky crest, eye
    cv.circle(H, HEAD_R, SKIN)
    crest = [(2.2, 3.4), (0.8, 6.9), (-1.0, 5.4), (-2.6, 8.2), (-3.8, 5.2), (-6.9, 6.6), (-5.0, 2.4), (-7.4, 1.0), (-4.6, -0.6), (-3.2, -2.2), (-1.0, 1.2), (1.2, 2.0)]
    cv.poly([add(H, rot(c, lean)) for c in crest], HAIR)
    cv.circle(add(H, rot((2.5, 0.6), lean)), 0.7, DETAIL, shade=False)

    draw_arm(cv, sk["near"], False, p["hands"])
    return sk


# ---------------------------------------------------------------------------
# Poses (px at nominal scale; facing right; fists relative to shoulder)
# ---------------------------------------------------------------------------

CROUCH = dict(pelvis=(0, 11), lean=32, near_fist=(6, 5), far_fist=(10, 1), far_ankle=(10, 1.2), near_ankle=(-8, 1.2))
TUCK = dict(pelvis=(0, 20), lean=14, near_fist=(5, 6), far_fist=(8, 3), far_ankle=(7, 7), near_ankle=(-3, 9), tails=(-9, -3))

POSES = {
    "idle0": {},
    "idle1": dict(pelvis=(0, 23.4), near_fist=(6, 3.5), far_fist=(11, -1.5)),
    "walk0": dict(pelvis=(0.5, 24.4), far_ankle=(9, 1.2), near_ankle=(-8, 1.2)),
    "walk1": dict(pelvis=(1, 25.2), far_ankle=(5, 1.2), near_ankle=(-1, 5)),
    "walk2": dict(pelvis=(0.5, 24.4), far_ankle=(-3, 1.2), near_ankle=(7, 1.2)),
    "walk3": dict(pelvis=(1, 25.2), far_ankle=(3, 5), near_ankle=(1, 1.2)),
    "crouch": CROUCH,
    "jump": TUCK,
    "jump_rise": dict(pelvis=(0, 26), lean=6, near_fist=(5, 7), far_fist=(10, 3), far_ankle=(4, 2), near_ankle=(-3, 5), tails=(-8, -4)),
    "punch_wind": dict(lean=12, near_fist=(-2, -1), far_fist=(9, 2)),
    "punch_l": dict(lean=12, far_fist=(30, 1), near_fist=(6, 4)),
    "punch_m": dict(pelvis=(1, 24), lean=18, near_fist=(30, 2), far_fist=(5, 3)),
    "punch_h": dict(pelvis=(3, 23), lean=24, near_fist=(30, 3), far_fist=(-1, -4), far_ankle=(14, 1.2)),
    "kick_wind": dict(lean=2, far_ankle=(7, 11), near_ankle=(-6, 1.2), far_foot="point"),
    "kick_l": dict(pelvis=(-1, 25), lean=-4, far_ankle=(28, 10), near_ankle=(-7, 1.2), far_foot="point"),
    "kick_m": dict(pelvis=(-2, 26), lean=-10, near_ankle=(30, 22), far_ankle=(-2, 1.2), near_foot="point", near_fist=(4, 3), far_fist=(8, 0)),
    "kick_h": dict(pelvis=(-3, 27), lean=-20, near_ankle=(24, 44), far_ankle=(-3, 1.2), near_foot="point", near_fist=(6, 2), far_fist=(-9, -6)),
    "cpunch_l": dict(CROUCH, far_fist=(26, 0)),
    "cpunch_m": dict(CROUCH, lean=34, near_fist=(28, 1), far_fist=(6, 3)),
    "cupper": dict(pelvis=(2, 18), lean=8, near_fist=(7, 30), near_elbow=-1, far_fist=(6, 2), far_ankle=(9, 1.2), near_ankle=(-8, 1.2)),
    "ckick_l": dict(CROUCH, far_ankle=(24, 3), far_foot="point"),
    "ckick_m": dict(CROUCH, pelvis=(-1, 10.5), lean=34, far_ankle=(29, 2), far_foot="point"),
    "sweep": dict(pelvis=(-2, 11), lean=40, near_fist=(8, -10), far_fist=(12, -12), near_ankle=(31, 2), near_foot="point", far_ankle=(-6, 1.2)),
    "jpunch": dict(TUCK, lean=24, near_fist=(24, -10), far_fist=(4, 4)),
    "jkick": dict(pelvis=(0, 22), lean=-14, far_ankle=(25, 6), far_foot="point", near_ankle=(-5, 12), near_fist=(5, 5), far_fist=(8, 1), tails=(-9, -2)),
    "fire_wind": dict(pelvis=(-1, 23), lean=0, near_fist=(-7, -9), far_fist=(-5, -8), hands="palm", far_ankle=(12, 1.2), near_ankle=(-10, 1.2)),
    "fire": dict(pelvis=(3, 22), lean=14, near_fist=(30, -1), far_fist=(30, 1.5), hands="palm", far_ankle=(14, 1.2), near_ankle=(-10, 1.2), tails=(-9, -4)),
    "uppercut": dict(pelvis=(2, 30), lean=-4, near_fist=(5, 30), far_fist=(-4, -6), far_ankle=(6, 15), near_ankle=(-1, 4), near_foot="point", tails=(-6, -9)),
    "spin_a": dict(pelvis=(0, 30), lean=0, far_ankle=(31, 30), far_foot="point", near_ankle=(-2, 9), near_fist=(-20, 0), far_fist=(20, 0), tails=(-10, 0)),
    "spin_b": dict(pelvis=(0, 30), lean=0, far_ankle=(-31, 30), far_foot="point", near_ankle=(2, 9), near_fist=(20, 0), far_fist=(-20, 0), tails=(10, 0)),
    "hit": dict(pelvis=(-3, 24), lean=-20, tilt=-12, near_fist=(-7, -9), far_fist=(2, -11), far_ankle=(8, 1.2), near_ankle=(-10, 1.2), tails=(-4, -8)),
    "hit_c": dict(CROUCH, pelvis=(-2, 11.5), lean=4, tilt=-12, near_fist=(-3, -6), far_fist=(3, -8)),
    "block": dict(pelvis=(-1, 24), lean=-2, near_fist=(7, 9), far_fist=(9, 7), far_ankle=(8, 1.2), near_ankle=(-10, 1.2)),
    "block_c": dict(CROUCH, pelvis=(-1, 11), lean=20, near_fist=(7, 8), far_fist=(9, 6)),
    "block_air": dict(TUCK, near_fist=(7, 9), far_fist=(9, 7)),
    "airhit": dict(pelvis=(0, 22), lean=-70, tilt=-10, far_ankle=(18, 30), near_ankle=(14, 24), near_fist=(-8, 6), far_fist=(-10, 2), tails=(4, 8)),
    "down": dict(pelvis=(0, 3.5), lean=-90, far_ankle=(25, 2), near_ankle=(23, 1.5), near_fist=(-3, -3), far_fist=(2, -3), near_foot="point", far_foot="point", tails=(6, -1)),
    "throw": dict(pelvis=(2, 24), lean=16, near_fist=(17, -2), far_fist=(15, 1), far_ankle=(12, 1.2)),
    "win": dict(pelvis=(0, 25.5), lean=0, near_fist=(2, 20), near_elbow=-1, far_fist=(7, -12), far_ankle=(9, 1.2), near_ankle=(-9, 1.2)),
}

# striking limb for hitbox extraction: (pose, side, "arm"|"leg")
STRIKES = {
    "punch_l": ("far", "arm"),
    "punch_m": ("near", "arm"),
    "punch_h": ("near", "arm"),
    "kick_l": ("far", "leg"),
    "kick_m": ("near", "leg"),
    "kick_h": ("near", "leg"),
    "cpunch_l": ("far", "arm"),
    "cpunch_m": ("near", "arm"),
    "cupper": ("near", "arm"),
    "ckick_l": ("far", "leg"),
    "ckick_m": ("far", "leg"),
    "sweep": ("near", "leg"),
    "jpunch": ("near", "arm"),
    "jkick": ("far", "leg"),
    "uppercut": ("near", "arm"),
    "spin_a": ("far", "leg"),
    "throw": ("near", "arm"),
}


# ---------------------------------------------------------------------------
# Effects (origin = centre of the effect)
# ---------------------------------------------------------------------------


def draw_fireball(cv, big, phase):
    r = 8.5 if big else 5.0
    for i in range(4):
        a = phase * 0.9 + i * 1.7
        tail = [(-r * 0.2, r * 0.7), (-r * (2.2 + 0.4 * math.sin(a)), r * (0.5 * math.cos(a))), (-r * 0.2, -r * 0.7)]
        cv.poly(tail, GLOW)
    cv.circle((0, 0), r * 1.25, GLOW)
    cv.circle((r * 0.15, 0), r * 0.75, CORE)


def draw_spark(cv, size, block):
    if block:
        cv.seg((-2, size), (2.5, 0), 2.0, SPARK, shade=False)
        cv.seg((2.5, 0), (-2, -size), 2.0, SPARK, shade=False)
        cv.seg((-5, size * 0.6), (-1.5, 0), 1.6, SPARK, shade=False)
        cv.seg((-1.5, 0), (-5, -size * 0.6), 1.6, SPARK, shade=False)
        return
    pts = []
    for i in range(16):
        a = i * math.pi / 8
        rr = size if i % 2 == 0 else size * 0.35
        pts.append((math.cos(a) * rr, math.sin(a) * rr))
    cv.poly(pts, SPARK)


# ---------------------------------------------------------------------------
# Rasterise -> half blocks
# ---------------------------------------------------------------------------


def rasterize(cv):
    W, H = XMAX - XMIN, YMAX - YMIN
    rgba = cv.img.resize((W, H), Image.BOX)
    a = rgba.split()[3]
    # un-premultiply colour from the box filter by re-averaging opaque samples
    rgb = Image.new("RGB", cv.img.size)
    rgb.paste(cv.img.convert("RGB"))
    rgb_small = rgb.resize((W, H), Image.BOX).load()
    a_small = a.load()
    masks = {}
    for cl in range(1, 10):
        m = cv.cls.point(lambda x, cl=cl: 255 if x == cl else 0)
        masks[cl] = m.resize((W, H), Image.BOX).load()
    px = []
    for y in range(H):
        row = []
        for x in range(W):
            cov = a_small[x, y] / 255.0
            if cov < 0.45:
                row.append(None)
                continue
            r, g, b = rgb_small[x, y]
            lum = (0.299 * r + 0.587 * g + 0.114 * b) / cov
            best = max(range(1, 10), key=lambda c: masks[c][x, y])
            row.append((lum, best))
        px.append(row)
    return px


def to_cells(px):
    """Half blocks for half-filled cells, shade by luminance for full cells."""
    H, W = len(px), len(px[0])
    glyphs, classes = [], []
    for cy in range(0, H - 1, 2):
        gl, cl = [], []
        for cx in range(W):
            t, b = px[cy][cx], px[cy + 1][cx]
            if t is None and b is None:
                gl.append(" ")
                cl.append(".")
            elif b is None:
                gl.append("▀")
                cl.append(str(t[1]))
            elif t is None:
                gl.append("▄")
                cl.append(str(b[1]))
            else:
                lum = (t[0] + b[0]) / 2.0
                gl.append("░" if lum < 45 else "▒" if lum < 110 else "▓" if lum < 175 else "█")
                cl.append(str(t[1] if t[0] >= b[0] else b[1]))
        glyphs.append(gl)
        classes.append(cl)
    return glyphs, classes


def trim(glyphs, classes):
    """Trim empty borders. Returns (glyphs, classes, anchor_col, anchor_row)."""
    anchor_col = -XMIN  # column covering x in [0, 1)
    anchor_row = (YMAX - 2) // 2  # row covering y in [0, 2)
    rows = [i for i, r in enumerate(glyphs) if any(c != " " for c in r)]
    cols = [j for j in range(len(glyphs[0])) if any(r[j] != " " for r in glyphs)]
    if not rows:
        return [[" "]], [["."]], 0, 0
    r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    g = [r[c0 : c1 + 1] for r in glyphs[r0 : r1 + 1]]
    c = [r[c0 : c1 + 1] for r in classes[r0 : r1 + 1]]
    return g, c, anchor_col - c0, anchor_row - r0


def measure_height(k):
    cv = Canvas(k)
    draw_fighter(cv, POSES["idle0"])
    a = cv.img.split()[3].resize((XMAX - XMIN, YMAX - YMIN), Image.BOX)
    bbox = a.point(lambda x: 255 if x > 115 else 0).getbbox()
    return (YMAX - bbox[1])  # px above ground (ground is y=0 -> row YMAX)


def main():
    # Pick the global scale so the idle stance is exactly 30 rows (60 px) tall.
    k = 1.0
    for _ in range(4):
        k *= 59.6 / measure_height(k)

    out = ["# generated by tools/gen_sprites.py -- do not edit", f"# scale {k:.4f}"]
    preview = []
    sprites = []
    for name, pose in POSES.items():
        cv = Canvas(k)
        draw_fighter(cv, pose)
        sprites.append((name, cv))
    for i, phase in enumerate((0, 1)):
        for big in (False, True):
            cv = Canvas(1.0)
            draw_fireball(cv, big, phase)
            sprites.append((f"{'super' if big else 'fireball'}{i}", cv))
    for name, size, block in (("spark_big", 9, False), ("spark_small", 5, False), ("spark_block", 8, True)):
        cv = Canvas(1.0)
        draw_spark(cv, size, block)
        sprites.append((name, cv))

    for name, cv in sprites:
        g, c, ax, ay = trim(*to_cells(rasterize(cv)))
        out.append(f"sprite {name} {ax} {ay} {len(g[0])} {len(g)}")
        out.extend("".join(r) for r in g)
        out.extend("".join(r) for r in c)
        preview.append(f"== {name} ({len(g[0])}x{len(g)}) anchor {ax},{ay}")
        preview.extend("".join(r).rstrip() for r in g)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(sprites)} sprites, scale {k:.3f})")

    # Hitbox extents (sim units, forward from centre / up from feet).
    print("\n# striking-limb extents in sim units: x0 x1 y0 y1")
    for name, (side, limb) in STRIKES.items():
        sk = skeleton(POSES[name])
        L = sk[side]
        pts = [L["elbow"], L["wrist"]] if limb == "arm" else [L["knee"], L["ankle"], L["toe"]]
        pad = 2.8 if limb == "arm" else 2.0
        xs = [p[0] * k for p in pts]
        ys = [p[1] * k for p in pts]
        u = UNITS_PER_PX
        print(f"{name:10s} {round((min(xs) - pad) * u):5d} {round((max(xs) + pad) * u):5d} {round((min(ys) - pad) * u):5d} {round((max(ys) + pad) * u):5d}")
    for name in ("idle0", "crouch", "jump"):
        cv = Canvas(k)
        draw_fighter(cv, POSES[name])
        a = cv.img.split()[3].resize((XMAX - XMIN, YMAX - YMIN), Image.BOX).point(lambda x: 255 if x > 115 else 0)
        bb = a.getbbox()
        u = UNITS_PER_PX
        print(f"body {name:8s} x {round((bb[0] + XMIN) * u)}..{round((bb[2] + XMIN) * u)}  y {round((YMAX - bb[3]) * u)}..{round((YMAX - bb[1]) * u)}")

    if "--preview" in sys.argv:
        print("\n".join(preview))


if __name__ == "__main__":
    main()
