  """Fairy flower: a 3D render written with NumPy and Pillow only."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 720          # output width and height in pixels
SS = 2              # supersampling for smooth edges
W = SIZE * SS
rng = np.random.default_rng(7)

clouds = []         # (points, normals, colours, glow)


def add(P, colour, glow=0.0):
    """Store a surface grid P (rows, cols, 3) with its normals."""
    a = np.gradient(P, axis=0)
    b = np.gradient(P, axis=1)
    N = np.cross(a, b)
    N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-9
    glow = np.broadcast_to(glow, P.shape[:2])
    clouds.append((P.reshape(-1, 3), N.reshape(-1, 3),
                   np.broadcast_to(colour, P.shape).reshape(-1, 3),
                   glow.reshape(-1)))


def mix(a, b, t):
    return np.asarray(a) * (1 - t[..., None]) + np.asarray(b) * t[..., None]


def petal(angle, length, width, rise, curl, base_z, mid, tip):
    u = np.linspace(0, 1, 800)
    v = np.linspace(-1, 1, 520)
    U, V = np.meshgrid(u, v, indexing="ij")
    half = width * np.sin(np.pi * U ** 0.8) ** 0.85 * (1 - 0.25 * U ** 3)
    r = 0.15 + length * (U * np.cos(rise * 0.6) - 0.10 * U ** 3)
    side = V * half
    z = (base_z + length * np.sin(rise) * U + curl * U ** 3
         + 0.55 * half * V ** 2
         + 0.025 * np.sin(7 * np.pi * V) * np.sin(np.pi * U)
         + 0.04 * np.sin(9 * U + 3 * angle) * V ** 4)
    c, s = np.cos(angle), np.sin(angle)
    P = np.stack([r * c - side * s, r * s + side * c, z], axis=2)

    col = mix([255, 240, 205], mid, np.clip(U * 2.2, 0, 1))
    col = mix(col, tip, np.clip((U - 0.5) * 2, 0, 1) ** 1.3)
    veins = (0.5 + 0.5 * np.cos(V * 38 / (0.6 + U))) ** 8
    col = col * (1 - 0.16 * veins * np.sin(np.pi * U))[..., None]
    rim = np.clip((np.abs(V) - 0.85) / 0.15, 0, 1)
    col = mix(col, [255, 225, 250], 0.7 * rim * U)
    glow = 0.55 * np.exp(-5 * U) + 0.12 * rim * U
    add(P, col, glow)


def tube(path, radius, colour, glow=0.0, sides=60):
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.cross(t, [0.3, 0.9, 0.1])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(t, a)
    th = np.linspace(0, 2 * np.pi, sides)[None, :, None]
    rad = np.broadcast_to(radius, len(path))[:, None, None]
    P = path[:, None] + rad * (a[:, None] * np.cos(th) + b[:, None] * np.sin(th))
    add(P, colour, glow)


def ball(centre, radius, colour, glow, n=70):
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n))
    P = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], 2)
    add(centre + radius * P, colour, glow)


# Petal rings: count, length, width, rise, curl, height, middle and tip colour
rings = [
    (9, 2.75, 0.62, 0.22, 0.30, -0.10, (205, 95, 215), (105, 50, 190)),
    (8, 2.35, 0.55, 0.52, 0.28, 0.00, (240, 115, 205), (160, 55, 185)),
    (7, 1.85, 0.46, 0.85, 0.12, 0.08, (255, 160, 215), (220, 70, 180)),
    (5, 1.30, 0.34, 1.12, -0.05, 0.12, (255, 205, 225), (245, 110, 190)),
]
for k, (count, ln, wd, rise, curl, bz, mid, tip) in enumerate(rings):
    for i in range(count):
        jitter = rng.uniform(-0.06, 0.06)
        petal(2 * np.pi * i / count + 0.37 * k + jitter,
              ln * rng.uniform(0.93, 1.06), wd, rise + jitter, curl,
              bz, mid, tip)

# Glowing centre and stamens
ball(np.array([0, 0, 0.22]), 0.30, (255, 200, 80), 0.55, 220)
for i in range(46):
    ang = i * 2.39996
    spread = 0.15 + 0.55 * np.sqrt(i / 46)
    s = np.linspace(0, 1, 160)[:, None]
    end = np.array([np.cos(ang) * spread, np.sin(ang) * spread,
                    1.15 - 0.35 * spread + rng.uniform(-0.08, 0.08)])
    start = np.array([0.1 * np.cos(ang), 0.1 * np.sin(ang), 0.25])
    path = start + (end - start) * s
    path[:, 2] += 0.25 * np.sin(np.pi * s[:, 0])
    tube(path, 0.012, (255, 225, 150), 0.6, 14)
    ball(end, 0.040, (255, 235, 140), 1.0, 50)

# Curved stem
s = np.linspace(0, 1, 900)
stem = np.stack([0.45 * np.sin(2.2 * s), 0.2 * s ** 2, -0.05 - 4.2 * s], axis=1)
tube(stem, 0.13 - 0.02 * s, (70, 135, 80), 0.0, 120)


def leaf(angle, z, length):
    U, V = np.meshgrid(np.linspace(0, 1, 800), np.linspace(-1, 1, 400),
                       indexing="ij")
    half = 0.55 * np.sin(np.pi * U ** 0.75)
    r = 0.4 + length * U
    side = V * half
    h = z + 1.1 * U - 0.8 * U ** 2 + 0.3 * half * np.abs(V)
    c, s = np.cos(angle), np.sin(angle)
    P = np.stack([r * c - side * s, r * s + side * c, h], axis=2)
    col = mix([35, 90, 62], [95, 165, 95], U)
    vein = np.maximum(np.exp(-(V / 0.04) ** 2),
                      0.6 * ((0.5 + 0.5 * np.cos((U * 9 - np.abs(V) * 2.4)
                                                 * 2 * np.pi)) ** 14))
    add(P, mix(col, [170, 215, 140], 0.55 * vein))


leaf(0.5, -2.9, 2.1)
leaf(3.5, -3.4, 1.9)

POINTS = np.concatenate([c[0] for c in clouds]).astype(np.float32)
NORMALS = np.concatenate([c[1] for c in clouds]).astype(np.float32)
COLOURS = np.concatenate([c[2] for c in clouds]).astype(np.float32)
GLOW = np.concatenate([c[3] for c in clouds]).astype(np.float32)
clouds.clear()


def background():
    """Twilight garden: sky, moonlight, distant trees, grass and bokeh."""
    y = np.linspace(0, 1, W)[:, None]
    stops = [0, 0.45, 0.68, 1]
    cols = [(8, 14, 40), (34, 62, 92), (46, 82, 70), (6, 18, 14)]
    img = np.stack([np.interp(y, stops, [c[i] for c in cols])
                    for i in range(3)], axis=2).repeat(W, axis=1)
    yy, xx = np.mgrid[0:W, 0:W] / W
    moon = np.exp(-((xx - 0.80) ** 2 + (yy - 0.14) ** 2) / 0.05)[..., None]
    img += moon * np.array([75, 95, 120])
    base = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))

    def layer(draw_fn, blur):
        im = Image.new("RGBA", (W, W))
        draw_fn(ImageDraw.Draw(im))
        base.paste(im := im.filter(ImageFilter.GaussianBlur(blur * SS)),
                   (0, 0), im)

    def trees(d):
        for _ in range(900):
            x, h = rng.uniform(0, W), rng.uniform(0.46, 0.75) * W
            if rng.random() < 0.55:
                x = rng.choice([rng.uniform(0, .28), rng.uniform(.74, 1)]) * W
                h = rng.uniform(0.12, 0.7) * W
            r = rng.uniform(10, 38) * SS
            g = int(rng.uniform(26, 60))
            d.ellipse([x - r, h - r, x + r, h + r], (10, g, g - 4, 190))

    def grass(d):
        for _ in range(1100):
            x = rng.uniform(0, W)
            h = rng.uniform(0.05, 0.22) * W
            g = int(rng.uniform(40, 105))
            d.line([(x, W), (x + rng.uniform(-.04, .04) * W, W - h)],
                   (18, g, g // 2, 235), int(rng.uniform(2, 6) * SS))

    def bokeh(d):
        for _ in range(75):
            x, y = rng.uniform(0, W), rng.uniform(0.05, 0.9) * W
            r = rng.uniform(3, 20) * SS
            c = [(255, 220, 140), (170, 225, 255), (210, 255, 180)]
            d.ellipse([x - r, y - r, x + r, y + r],
                      c[rng.integers(3)] + (int(rng.uniform(25, 100)),))

    layer(trees, 11)
    layer(grass, 4)
    layer(bokeh, 4)
    return np.asarray(base, np.float32)


BACK = background()
EL = np.radians(25)


def view(v, azim):
    c, s = np.cos(azim), np.sin(azim)
    x = v[:, 0] * c - v[:, 1] * s
    y = v[:, 0] * s + v[:, 1] * c
    z = v[:, 2]
    return (x, z * np.cos(EL) + y * np.sin(EL),           # right, up
            y * np.cos(EL) - z * np.sin(EL))              # depth (away)


# Sparkles drifting around the flower
SP = np.stack([rng.uniform(-3.2, 3.2, 110), rng.uniform(-3.2, 3.2, 110),
               rng.uniform(-1.5, 3.0, 110)], axis=1)
PHASE = rng.uniform(0, 2 * np.pi, 110)


def render(frame, total):
    t = 2 * np.pi * frame / total
    x, up, depth = view(POINTS, t)
    persp = 14 / (14 + depth)
    scale = W / 7.6
    px = (W / 2 + x * persp * scale).astype(np.int32)
    py = (W * 0.46 - (up + 0.55) * persp * scale).astype(np.int32)
    inside = (px >= 0) & (px < W - 1) & (py >= 0) & (py < W - 1)
    idx = np.flatnonzero(inside)
    order = idx[np.argsort(-depth[idx], kind="stable")]    # far to near

    pix = np.full(W * W, -1, np.int64)
    flat = py[order] * W + px[order]
    for off in (W + 1, W, 1, 0):                           # 2x2 splats
        pix[flat + off] = order
    hit = np.flatnonzero(pix >= 0)
    i = pix[hit]

    nx, nup, nd = view(NORMALS[i], t)
    flip = np.where(nd > 0, -1.0, 1.0)                     # face the camera
    nx, nup, nd = nx * flip, nup * flip, nd * flip
    key = np.clip(nx * 0.40 + nup * 0.68 - nd * 0.61, 0, 1)
    back = np.clip(-nx * 0.7 + nup * 0.5 + nd * 0.2, 0, 1)
    facing = np.clip(-nd, 0, 1)
    shade = (0.34 + 0.76 * key)[:, None]
    col = COLOURS[i] * shade
    col += back[:, None] * np.array([40, 70, 120])          # moon light
    col += ((1 - facing) ** 3)[:, None] * np.array([85, 65, 130])
    col += (key ** 24 * 60)[:, None]                        # soft shine
    glow = GLOW[i][:, None]
    col = col * (1 - 0.6 * glow) + (COLOURS[i] * 0.5 + [110, 90, 45]) * glow

    img = BACK.reshape(-1, 3).copy()
    img[hit] = col
    img = img.reshape(W, W, 3)
    light = np.zeros((W * W, 3), np.float32)
    light[hit] = col * glow
    light = np.clip(light.reshape(W, W, 3), 0, 255).astype(np.uint8)
    light = Image.fromarray(light)

    # sparkles and fairy dust
    dust = Image.new("RGB", (W, W))
    d = ImageDraw.Draw(dust)
    sx, su, sd = view(SP + np.c_[np.zeros((110, 2)),
                                 0.12 * np.sin(t + PHASE)], t)
    p = 14 / (14 + sd)
    for k in range(110):
        a = W / 2 + sx[k] * p[k] * scale
        b = W * 0.46 - (su[k] + 0.55) * p[k] * scale
        tw = 0.5 + 0.5 * np.sin(5 * t + PHASE[k])
        r = (1 + 3 * tw) * SS * p[k]
        c = tuple(int(v * (0.35 + 0.65 * tw)) for v in (255, 228, 160))
        d.ellipse([a - r / 2, b - r / 2, a + r / 2, b + r / 2], c)
        if k % 6 == 0:
            d.line([a - 4 * r, b, a + 4 * r, b], c, SS)
            d.line([a, b - 4 * r, a, b + 4 * r], c, SS)

    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    out = np.asarray(out.resize((SIZE, SIZE), Image.LANCZOS), np.float32)

    def bloom(layer, blur, gain):
        small = layer.resize((SIZE, SIZE), Image.BILINEAR)
        small = small.filter(ImageFilter.GaussianBlur(blur))
        return np.asarray(small, np.float32) * gain

    add_light = (bloom(light, 6, 0.9) + bloom(light, 30, 1.1)
                 + bloom(dust, 0.5, 1.0) + bloom(dust, 6, 2.2))
    out = 255 - (255 - out) * (1 - np.clip(add_light, 0, 255) / 255)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE - 0.5
    out *= (1 - 0.7 * (xx ** 2 + yy ** 2))[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    render(0, 48).save("fairy_flower.png")
    print("Saved fairy_flower.png. Now making the animation...")
    frames = [render(f, 48) for f in range(48)]
    frames[0].save("fairy_flower.gif", save_all=True,
                   append_images=frames[1:], duration=100, loop=0)
    print("Saved fairy_flower.gif")
