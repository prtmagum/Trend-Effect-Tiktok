"""iPhone FaceTime Reactions-style real-time visual effects in OpenCV + NumPy.

Effects:
  - 'rain'      : Volumetric storm cloud + multi-layered pouring rain + cool moody grade
  - 'love'      : 3D glossy floating hearts spawning from the user's hands
  - 'laser'     : Darkened club mood + sweeping glowing neon laser beams + sparkles
  - 'fireworks' : Colorful bursting firework rockets with glowing trails (bonus)
  - 'confetti'  : 3D tumbling multi-colored confetti shower (bonus)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _blend_bgra(
    dst: np.ndarray,
    sprite: np.ndarray,
    cx: float,
    cy: float,
    alpha_scale: float = 1.0,
) -> None:
    """Alpha-blend a BGRA uint8 sprite centered at (cx, cy) onto BGR dst in-place."""
    if alpha_scale <= 0.01:
        return
    sh, sw = sprite.shape[:2]
    dh, dw = dst.shape[:2]

    x1 = int(round(cx - sw * 0.5))
    y1 = int(round(cy - sh * 0.5))
    x2 = x1 + sw
    y2 = y1 + sh

    if x2 <= 0 or y2 <= 0 or x1 >= dw or y1 >= dh:
        return

    sx1 = max(0, -x1)
    sy1 = max(0, -y1)
    sx2 = sw - max(0, x2 - dw)
    sy2 = sh - max(0, y2 - dh)

    dx1 = max(0, x1)
    dy1 = max(0, y1)
    dx2 = dx1 + (sx2 - sx1)
    dy2 = dy1 + (sy2 - sy1)

    if dx2 <= dx1 or dy2 <= dy1:
        return

    patch = sprite[sy1:sy2, sx1:sx2]
    alpha = (patch[:, :, 3:4].astype(np.float32) * (alpha_scale / 255.0))
    roi = dst[dy1:dy2, dx1:dx2].astype(np.float32)
    fg = patch[:, :, :3].astype(np.float32)
    blended = fg * alpha + roi * (1.0 - alpha)
    dst[dy1:dy2, dx1:dx2] = np.clip(blended, 0, 255).astype(np.uint8)


def _create_3d_heart_sprite(
    size: int = 128,
    base_bgr: Tuple[int, int, int] = (38, 36, 238),
) -> np.ndarray:
    """Generate a plump, 3D glossy Apple-style heart sprite (BGRA uint8)."""
    # Coordinate grid: x in [-1.35, 1.35], y flipped so lobes sit at top
    lin = np.linspace(-1.35, 1.35, size, dtype=np.float32)
    xx, yy_raw = np.meshgrid(lin, lin)
    yy = -yy_raw + 0.08  # shift slightly downward for balanced centering

    # Implicit heart equation: (x^2 + y^2 - 1)^3 - x^2 * y^3 <= 0
    f = (xx * xx + yy * yy - 1.0) ** 3 - (xx * xx) * (yy ** 3)

    # Anti-aliased soft alpha mask
    mask_bin = (f <= 0.0).astype(np.uint8)
    alpha_f = np.clip(0.5 - f * 7.5, 0.0, 1.0)
    alpha_f = cv2.GaussianBlur(alpha_f, (3, 3), 0.7)

    # Smooth pillowy 3D height map via distance transform
    dist = cv2.distanceTransform(mask_bin, cv2.DIST_L2, 5)
    max_d = float(dist.max()) if dist.max() > 0 else 1.0
    d_norm = cv2.GaussianBlur(dist / max_d, (9, 9), 2.5)
    # Dome profile: z = sqrt(1 - (1 - d)^2)
    z = np.sqrt(np.clip(1.0 - (1.0 - d_norm) ** 2, 0.0, 1.0))

    # Surface normals from spatial gradient of height field
    gy, gx = np.gradient(z)
    nx = -gx * 16.0
    ny = -gy * 16.0
    nz = np.ones_like(z)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= n_len
    ny /= n_len
    nz /= n_len

    # Key light from upper-left front
    lx, ly, lz = -0.42, -0.52, 0.74
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)

    # Blinn-Phong specular highlight for glossy finish (balanced to preserve rich red)
    hx, hy, hz = lx, ly, lz + 1.0
    h_len = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx, hy, hz = hx / h_len, hy / h_len, hz / h_len
    ndoth = np.clip(nx * hx + ny * ly + nz * hz, 0.0, 1.0)
    spec = (ndoth ** 24.0) * 0.48

    # Soft rim light on bottom-right edge
    rim = np.clip((1.0 - nz) ** 2.2, 0.0, 1.0) * 0.22

    # Combine lighting with base color
    b0, g0, r0 = [c / 255.0 for c in base_bgr]
    shade = 0.44 + 0.68 * ndotl
    out_b = np.clip(b0 * shade + spec * 0.80 + rim * 0.14, 0.0, 1.0)
    out_g = np.clip(g0 * shade + spec * 0.80 + rim * 0.16, 0.0, 1.0)
    out_r = np.clip(r0 * shade + spec * 0.92 + rim * 0.30, 0.0, 1.0)

    # Crisp subtle glossy highlight oval on upper-left lobe
    hl = np.exp(-(((xx + 0.44) / 0.20) ** 2 + ((yy - 0.48) / 0.14) ** 2)) * 0.24
    out_b = np.clip(out_b + hl, 0.0, 1.0)
    out_g = np.clip(out_g + hl, 0.0, 1.0)
    out_r = np.clip(out_r + hl, 0.0, 1.0)

    sprite = np.zeros((size, size, 4), dtype=np.uint8)
    sprite[:, :, 0] = (out_b * 255).astype(np.uint8)
    sprite[:, :, 1] = (out_g * 255).astype(np.uint8)
    sprite[:, :, 2] = (out_r * 255).astype(np.uint8)
    sprite[:, :, 3] = (alpha_f * 255).astype(np.uint8)
    return sprite


def _create_storm_cloud_sprite(width: int, height: int) -> np.ndarray:
    """Create a soft volumetric storm cloud sprite (BGRA uint8) spanning the top."""
    cw = int(width * 1.15)
    ch = max(int(height * 0.30), 120)

    alpha = np.zeros((ch, cw), dtype=np.float32)
    shade = np.zeros((ch, cw), dtype=np.float32)

    rng = random.Random(42)
    # Build overlapping cloud puffs concentrated across the upper band
    puffs = [
        # (rel_x, rel_y, rel_rx, rel_ry, density, brightness)
        (0.50, 0.30, 0.34, 0.36, 0.92, 0.72),
        (0.28, 0.28, 0.26, 0.30, 0.85, 0.76),
        (0.72, 0.28, 0.26, 0.30, 0.85, 0.76),
        (0.14, 0.20, 0.20, 0.24, 0.72, 0.80),
        (0.86, 0.20, 0.20, 0.24, 0.72, 0.80),
        (0.40, 0.44, 0.24, 0.28, 0.80, 0.56),
        (0.62, 0.44, 0.24, 0.28, 0.80, 0.56),
        (0.50, 0.50, 0.20, 0.24, 0.72, 0.50),
    ]
    # Add fine fluffy bumps along the bottom rim
    for _ in range(18):
        rx = rng.uniform(0.12, 0.88)
        ry = rng.uniform(0.12, 0.48)
        rad_x = rng.uniform(0.08, 0.16)
        rad_y = rng.uniform(0.12, 0.22)
        dens = rng.uniform(0.45, 0.75)
        br = rng.uniform(0.48, 0.86)
        puffs.append((rx, ry, rad_x, rad_y, dens, br))

    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    for rx, ry, rad_x, rad_y, dens, br in puffs:
        px = rx * cw
        py = ry * ch
        ax = max(rad_x * cw, 1.0)
        ay = max(rad_y * ch, 1.0)
        d2 = ((xx - px) / ax) ** 2 + ((yy - py) / ay) ** 2
        puff = np.exp(-d2 * 1.45) * dens
        # Soft union for alpha and weighted brightness
        alpha = np.clip(alpha + puff * (1.0 - alpha * 0.65), 0.0, 1.0)
        shade = np.maximum(shade, puff * br)

    # Smooth for fluffy cottony billowing cloud puffs (not overly washed out)
    k = max(17, (ch // 9) | 1)
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    shade = cv2.GaussianBlur(shade, (k, k), 0)
    # Sharpen cloud silhouette gently so billowing puffs read distinctly
    alpha = np.clip((alpha - 0.10) * 1.38, 0.0, 0.96)

    # Vertical gradient: bright puffy overcast top, distinct darker thundercloud belly
    v_grad = np.linspace(1.12, 0.54, ch, dtype=np.float32)[:, None]
    gray = np.clip((88.0 + shade * 138.0) * v_grad, 58.0, 232.0)

    # Fade alpha cleanly at very bottom so there's never a hard box border
    bottom_fade = np.ones((ch, 1), dtype=np.float32)
    fade_rows = max(16, ch // 6)
    bottom_fade[-fade_rows:, 0] = np.linspace(1.0, 0.0, fade_rows)
    alpha = np.clip(alpha * bottom_fade, 0.0, 0.96)

    sprite = np.zeros((ch, cw, 4), dtype=np.uint8)
    sprite[:, :, 0] = np.clip(gray * 1.04, 0, 255).astype(np.uint8)  # subtle cool blue tint
    sprite[:, :, 1] = np.clip(gray * 1.00, 0, 255).astype(np.uint8)
    sprite[:, :, 2] = np.clip(gray * 0.97, 0, 255).astype(np.uint8)
    sprite[:, :, 3] = (alpha * 255).astype(np.uint8)
    return sprite


@dataclass
class _HeartParticle:
    x: float
    y: float
    vx: float
    vy: float
    target_scale: float
    age: float
    max_age: float
    sway_amp: float
    sway_freq: float
    sway_phase: float
    tilt_amp: float
    variant: int


@dataclass
class _RainDrop:
    x: float
    y: float
    speed: float
    length: float
    layer: int  # 0=far, 1=mid, 2=near


@dataclass
class _Spark:
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    age: float
    max_age: float
    size: float


@dataclass
class _ConfettiPiece:
    x: float
    y: float
    vx: float
    vy: float
    w: float
    h: float
    angle: float
    spin: float
    tumble: float
    tumble_speed: float
    color: Tuple[int, int, int]
    age: float
    max_age: float


class RainEffect:
    """Storm cloud at top + multi-layered pouring rain + cool moody atmosphere."""

    def __init__(self) -> None:
        self.intensity: float = 0.0
        self._cloud_sprite: Optional[np.ndarray] = None
        self._cloud_dims: Tuple[int, int] = (0, 0)
        self._drops: List[_RainDrop] = []
        self._time: float = 0.0
        self._flash: float = 0.0
        self._next_flash: float = 1.6

    def _ensure_cloud(self, w: int, h: int) -> None:
        if self._cloud_dims != (w, h):
            self._cloud_sprite = _create_storm_cloud_sprite(w, h)
            self._cloud_dims = (w, h)

    def _spawn_drop(self, w: int, h: int, random_y: bool = False) -> _RainDrop:
        layer = random.choices([0, 1, 2], weights=[0.40, 0.40, 0.20])[0]
        speed = [h * 1.15, h * 1.65, h * 2.25][layer] * random.uniform(0.85, 1.18)
        length = [h * 0.040, h * 0.068, h * 0.105][layer] * random.uniform(0.85, 1.2)
        x = random.uniform(w * 0.04, w * 0.96)
        y = random.uniform(h * 0.05, h * 0.95) if random_y else random.uniform(h * 0.05, h * 0.17)
        return _RainDrop(x=x, y=y, speed=speed, length=length, layer=layer)

    def update_and_render(
        self, frame: np.ndarray, active: bool, dt: float
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        self._time += dt

        target = 1.0 if active else 0.0
        rate = 2.6 if active else 1.5
        self.intensity += (target - self.intensity) * min(1.0, dt * rate)
        if self.intensity < 0.01 and not self._drops:
            self.intensity = 0.0
            return frame

        self._ensure_cloud(w, h)

        # Spawn rain drops proportional to intensity
        desired = int(210 * self.intensity) if active else 0
        while len(self._drops) < desired:
            self._drops.append(self._spawn_drop(w, h, random_y=(len(self._drops) < 60 and self.intensity < 0.3)))

        # Advance rain drops
        wind_x = -w * 0.06  # subtle realistic rain slant
        alive_drops: List[_RainDrop] = []
        for d in self._drops:
            d.x += wind_x * dt
            d.y += d.speed * dt
            if d.y - d.length < h:
                alive_drops.append(d)
            elif active and self.intensity > 0.15:
                alive_drops.append(self._spawn_drop(w, h, random_y=False))
        self._drops = alive_drops

        # Occasional subtle cloud lightning flash
        if active and self.intensity > 0.65:
            self._next_flash -= dt
            if self._next_flash <= 0.0:
                self._flash = 0.45
                self._next_flash = random.uniform(1.8, 3.8)
        self._flash = max(0.0, self._flash - dt * 2.8)

        # 1. Moody stormy color grading (cool & slightly darker)
        k = self.intensity
        out = frame.astype(np.float32)
        dark = 1.0 - 0.24 * k + self._flash * 0.22
        out[:, :, 0] *= dark * (1.0 + 0.08 * k)  # cooler blue channel
        out[:, :, 1] *= dark * (1.0 + 0.01 * k)
        out[:, :, 2] *= dark * (1.0 - 0.08 * k)
        out = np.clip(out, 0, 255).astype(np.uint8)

        # 2. Render multi-layered rain streaks on overlay with subtle vertical motion softness
        rain_layer = np.zeros_like(out)
        for d in self._drops:
            x1, y1 = int(d.x), int(d.y)
            x2 = int(d.x - wind_x * (d.length / max(d.speed, 1.0)))
            y2 = int(d.y - d.length)
            if d.layer == 0:
                color = (125, 122, 118)
                thick = 1
            elif d.layer == 1:
                color = (175, 172, 168)
                thick = 1
            else:
                color = (225, 222, 218)
                thick = 2
            cv2.line(rain_layer, (x2, y2), (x1, y1), color, thick, cv2.LINE_AA)

        rain_layer = cv2.GaussianBlur(rain_layer, (3, 5), 0)
        # Blend rain cleanly (additive-weighted so streaks look translucent & misty)
        rain_alpha = min(0.62, 0.58 * max(k, 0.35))
        out = cv2.addWeighted(out, 1.0, rain_layer, rain_alpha, 0)

        # 3. Render volumetric storm cloud at top with subtle drift
        if self._cloud_sprite is not None and k > 0.01:
            drift_x = math.sin(self._time * 0.7) * (w * 0.025)
            slide_y = (1.0 - k) * (-self._cloud_sprite.shape[0] * 0.45)
            cloud_cy = self._cloud_sprite.shape[0] * 0.40 + slide_y
            _blend_bgra(out, self._cloud_sprite, w * 0.5 + drift_x, cloud_cy, alpha_scale=min(1.0, k * 1.15))

            if self._flash > 0.05:
                # Soft lightning glow behind upper cloud
                glow = np.zeros_like(out)
                cv2.ellipse(
                    glow,
                    (int(w * 0.5 + drift_x), int(h * 0.12)),
                    (int(w * 0.35), int(h * 0.12)),
                    0, 0, 360,
                    (255, 240, 220),
                    -1,
                )
                glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=35)
                out = cv2.addWeighted(out, 1.0, glow, self._flash * 0.65, 0)

        return out


class LoveEffect:
    """3D glossy red hearts popping out from user's hands and floating upward."""

    def __init__(self) -> None:
        self.intensity: float = 0.0
        self._sprites = [
            _create_3d_heart_sprite(128, (35, 32, 242)),   # Apple red
            _create_3d_heart_sprite(128, (55, 42, 250)),   # Vivid crimson
            _create_3d_heart_sprite(128, (95, 58, 252)),   # Warm rose-red
        ]
        self._particles: List[_HeartParticle] = []
        self._spawn_acc: float = 0.0

    def _spawn_heart(self, origin: Tuple[float, float], w: int, h: int) -> _HeartParticle:
        ox, oy = origin
        jitter_x = random.uniform(-w * 0.06, w * 0.06)
        jitter_y = random.uniform(-h * 0.03, h * 0.03)
        scale_base = min(w, h) / 640.0
        return _HeartParticle(
            x=ox + jitter_x,
            y=oy + jitter_y,
            vx=random.uniform(-w * 0.19, w * 0.19),
            vy=-random.uniform(h * 0.25, h * 0.44),
            target_scale=random.uniform(0.38, 0.92) * max(0.75, scale_base),
            age=0.0,
            max_age=random.uniform(2.0, 3.0),
            sway_amp=random.uniform(22.0, 52.0),
            sway_freq=random.uniform(1.8, 3.4),
            sway_phase=random.uniform(0.0, math.tau),
            tilt_amp=random.uniform(7.0, 18.0),
            variant=random.randrange(len(self._sprites)),
        )

    def update_and_render(
        self,
        frame: np.ndarray,
        active: bool,
        dt: float,
        origin: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        target = 1.0 if active else 0.0
        self.intensity += (target - self.intensity) * min(1.0, dt * (3.2 if active else 2.0))

        spawn_pt = origin if origin is not None else (w * 0.5, h * 0.62)

        if active:
            # Burst a few immediately on start, then steady joyful stream
            if not self._particles:
                for _ in range(4):
                    self._particles.append(self._spawn_heart(spawn_pt, w, h))
            self._spawn_acc += dt * 7.5  # ~7-8 hearts per second
            while self._spawn_acc >= 1.0:
                self._spawn_acc -= 1.0
                if len(self._particles) < 38:
                    self._particles.append(self._spawn_heart(spawn_pt, w, h))

        if self.intensity < 0.01 and not self._particles:
            self.intensity = 0.0
            return frame

        out = frame.copy()

        # Subtle warm rosy ambient glow
        if self.intensity > 0.01:
            tint = np.empty_like(out)
            tint[:, :] = (160, 120, 255)
            out = cv2.addWeighted(out, 1.0, tint, 0.11 * self.intensity, 0)

        # Update and draw hearts sorted back-to-front by size for depth
        alive: List[_HeartParticle] = []
        for p in self._particles:
            p.age += dt
            if p.age >= p.max_age or p.y < -120:
                continue
            p.vx *= max(0.0, 1.0 - dt * 1.6)
            p.x += (p.vx + math.cos(p.age * p.sway_freq + p.sway_phase) * p.sway_amp) * dt
            p.y += p.vy * dt
            alive.append(p)
        self._particles = alive

        for p in sorted(self._particles, key=lambda q: q.target_scale):
            t_life = p.age / p.max_age
            # Elastic pop-in scale in first 0.25s, gentle grow as it rises
            pop = min(1.0, p.age / 0.24)
            pop_ease = 1.0 - (1.0 - pop) ** 3
            scale = p.target_scale * (0.25 + 0.85 * pop_ease) * (1.0 + 0.15 * t_life)

            # Fade out gracefully near end of life
            alpha = 1.0
            if t_life > 0.72:
                alpha = max(0.0, 1.0 - (t_life - 0.72) / 0.28)
            alpha *= min(1.0, p.age / 0.12)

            px_size = max(14, int(128 * scale))
            sprite = cv2.resize(
                self._sprites[p.variant],
                (px_size, px_size),
                interpolation=cv2.INTER_AREA,
            )

            # Subtle gentle tilt rotation
            angle = math.sin(p.age * p.sway_freq + p.sway_phase) * p.tilt_amp
            if abs(angle) > 1.0:
                center = (px_size * 0.5, px_size * 0.5)
                rot_m = cv2.getRotationMatrix2D(center, angle, 1.0)
                sprite = cv2.warpAffine(
                    sprite, rot_m, (px_size, px_size),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0, 0),
                )

            _blend_bgra(out, sprite, p.x, p.y, alpha_scale=alpha)

        return out


class LaserEffect:
    """iPhone-style darkened club room + volumetric glowing neon laser beams."""

    # Neon palettes (BGR): red-orange, lime-yellow, electric cyan, hot magenta
    PALETTES = [
        ((30, 70, 255), (45, 165, 255)),     # Fiery red-orange (referensi 2)
        ((35, 255, 215), (40, 255, 110)),    # Electric yellow-lime (referensi 2)
        ((255, 215, 30), (255, 95, 185)),    # Cyber cyan-magenta
        ((245, 55, 255), (120, 40, 255)),    # Neon purple-pink
    ]

    def __init__(self) -> None:
        self.intensity: float = 0.0
        self._time: float = 0.0
        self._sparkles: List[Tuple[float, float, float, float]] = []

    def update_and_render(
        self,
        frame: np.ndarray,
        active: bool,
        dt: float,
        person_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        self._time += dt

        target = 1.0 if active else 0.0
        rate = 4.0 if active else 2.2
        self.intensity += (target - self.intensity) * min(1.0, dt * rate)
        if self.intensity < 0.01:
            self.intensity = 0.0
            self._sparkles.clear()
            return frame

        k = self.intensity

        # Smoothly cycle vivid neon palettes every ~1.1s
        palette_pos = self._time / 1.15
        p_idx = int(palette_pos) % len(self.PALETTES)
        p_next = (p_idx + 1) % len(self.PALETTES)
        frac = palette_pos - math.floor(palette_pos)
        # Hold color solidly then quick crisp transition (like club lighting!)
        blend = max(0.0, (frac - 0.78) / 0.22)
        c1_a, c2_a = self.PALETTES[p_idx]
        c1_b, c2_b = self.PALETTES[p_next]
        col1 = tuple(int(c1_a[i] * (1 - blend) + c1_b[i] * blend) for i in range(3))
        col2 = tuple(int(c2_a[i] * (1 - blend) + c2_b[i] * blend) for i in range(3))

        # 1. Half-res volumetric glow buffer for silky-fast neon bloom
        gw, gh = max(160, w // 2), max(120, h // 2)
        glow_small = np.zeros((gh, gw, 3), dtype=np.uint8)
        core_full = np.zeros((h, w, 3), dtype=np.uint8)

        # Anchor points near upper edges (like stage/club laser emitters)
        emitters = [
            (0.05 * w, -0.02 * h, 0.0, col1),
            (0.95 * w, -0.02 * h, math.pi * 0.5, col2),
            (0.32 * w, -0.04 * h, 1.3, col1),
            (0.68 * w, -0.04 * h, 2.4, col2),
        ]

        beam_len = math.hypot(w, h) * 1.25
        pulse = 0.85 + 0.15 * math.sin(self._time * 14.0)

        for idx_e, (ex, ey, phase, color) in enumerate(emitters):
            # 2 sweeping beams per emitter
            for b in range(2):
                base_angle = math.pi * 0.5
                if idx_e == 0:
                    base_angle = math.pi * 0.30
                elif idx_e == 1:
                    base_angle = math.pi * 0.70

                sweep = math.sin(self._time * (2.4 + 0.35 * idx_e) + phase + b * 1.45) * 0.42
                ang = base_angle + sweep + (b - 0.5) * 0.22
                dx = math.cos(ang)
                dy = math.sin(ang)

                tx = ex + dx * beam_len
                ty = ey + dy * beam_len

                # Draw volumetric fan cone on half-res glow buffer
                perp_x, perp_y = -dy, dx
                spread = beam_len * 0.042
                poly_small = np.array(
                    [
                        [int(ex * 0.5), int(ey * 0.5)],
                        [int((tx + perp_x * spread) * 0.5), int((ty + perp_y * spread) * 0.5)],
                        [int((tx - perp_x * spread) * 0.5), int((ty - perp_y * spread) * 0.5)],
                    ],
                    dtype=np.int32,
                )
                cone_col = tuple(int(c * 0.55 * k * pulse) for c in color)
                cv2.fillConvexPoly(glow_small, poly_small, cone_col, cv2.LINE_AA)

                # Thick neon mid-beam on half-res glow buffer
                mid_col = tuple(int(c * 0.95 * k * pulse) for c in color)
                cv2.line(
                    glow_small,
                    (int(ex * 0.5), int(ey * 0.5)),
                    (int(tx * 0.5), int(ty * 0.5)),
                    mid_col,
                    max(4, gw // 80),
                    cv2.LINE_AA,
                )

                # Crisp white-hot laser core on full-res buffer
                white_col = tuple(int((200 + c * 0.21) * k * pulse) for c in color)
                cv2.line(
                    core_full,
                    (int(ex), int(ey)),
                    (int(tx), int(ty)),
                    white_col,
                    max(2, w // 320),
                    cv2.LINE_AA,
                )

        # Subtle floating disco bokeh sparkles (drawn additively onto core_full!)
        if active and len(self._sparkles) < 22 and random.random() < dt * 16:
            self._sparkles.append((
                random.uniform(w * 0.08, w * 0.92),
                random.uniform(h * 0.08, h * 0.85),
                0.0,
                random.uniform(0.5, 1.1),
            ))
        next_sparkles = []
        for sx, sy, age, max_age in self._sparkles:
            age += dt
            if age < max_age:
                next_sparkles.append((sx, sy, age, max_age))
                s_alpha = math.sin((age / max_age) * math.pi) * k
                r = max(2, int(4 * s_alpha))
                sc = tuple(int(min(255, c * 0.6 + 150) * s_alpha) for c in col2)
                cv2.circle(core_full, (int(sx), int(sy)), r, sc, -1, cv2.LINE_AA)
                cv2.circle(glow_small, (int(sx * 0.5), int(sy * 0.5)), max(2, r), sc, -1, cv2.LINE_AA)
        self._sparkles = next_sparkles

        # Blur glow buffer for authentic glowing laser bloom
        blur_k = max(15, (gw // 16) | 1)
        glow_small = cv2.GaussianBlur(glow_small, (blur_k, blur_k), 0)
        glow_full = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

        # 2. Darken background & add lasers behind subject
        frame_f = frame.astype(np.float32)
        bg_dark = 1.0 - (0.62 if person_mask is not None else 0.54) * k
        ambient_bg = np.array(col1, dtype=np.float32) * (0.10 * k)
        bg_layer = np.clip(frame_f * bg_dark + ambient_bg, 0, 255).astype(np.uint8)
        bg_layer = cv2.add(bg_layer, glow_full)
        bg_layer = cv2.add(bg_layer, core_full)

        if person_mask is None:
            return bg_layer

        # 3. Composite person cleanly IN FRONT of the lasers with realistic club rim-light
        # Process mask blur/erode at compact resolution (~320px wide) for 3x faster CPU speed
        mask = person_mask
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mw = min(320, w)
        mh = max(64, int(round(h * (mw / w))))
        mask_s = cv2.resize(mask.astype(np.float32), (mw, mh), interpolation=cv2.INTER_LINEAR)
        mask_s = cv2.GaussianBlur(mask_s, (5, 5), 0)
        mask_s = np.clip((mask_s - 0.18) / 0.68, 0.0, 1.0)

        # Inner neon rim-light around silhouette from backlight lasers
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inner_s = cv2.erode(mask_s, erode_k)
        inner_s = cv2.GaussianBlur(inner_s, (9, 9), 0)
        rim_s = np.clip(mask_s - inner_s, 0.0, 1.0)

        mask_full = cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        rim_full = cv2.resize(rim_s, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]

        # Slightly darken person to match club mood + subtle neon spill + rim backlight
        fg_dark = 1.0 - 0.34 * k
        ambient_fg = np.array(col1, dtype=np.float32) * (0.07 * k)
        rim_color = (np.array(col1, dtype=np.float32) * 0.55 + np.array(col2, dtype=np.float32) * 0.45)
        fg_layer = frame_f * fg_dark + ambient_fg + rim_full * rim_color * (0.55 * k)

        comp = fg_layer * mask_full + bg_layer.astype(np.float32) * (1.0 - mask_full)

        # Light atmospheric bloom spill (12%) wrapping gently around edges like club haze
        comp += glow_full.astype(np.float32) * (0.12 * k)
        return np.clip(comp, 0, 255).astype(np.uint8)


class FireworksEffect:
    """Bonus iPhone Reaction (Two Thumbs Up): Colorful bursting fireworks."""

    COLORS = [
        (60, 220, 255),   # Gold
        (255, 190, 50),   # Electric cyan
        (200, 70, 255),   # Magenta
        (80, 120, 255),   # Coral red
        (90, 255, 130),   # Mint green
    ]

    def __init__(self) -> None:
        self.intensity: float = 0.0
        self._sparks: List[_Spark] = []
        self._burst_timer: float = 0.0

    def _spawn_burst(self, w: int, h: int) -> None:
        bx = random.uniform(w * 0.18, w * 0.82)
        by = random.uniform(h * 0.14, h * 0.48)
        base_col = random.choice(self.COLORS)
        count = 54
        for i in range(count):
            ang = (i / count) * math.tau + random.uniform(-0.08, 0.08)
            spd = random.uniform(min(w, h) * 0.18, min(w, h) * 0.48)
            self._sparks.append(
                _Spark(
                    x=bx,
                    y=by,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    color=base_col,
                    age=0.0,
                    max_age=random.uniform(0.9, 1.5),
                    size=random.uniform(2.0, 4.2),
                )
            )

    def update_and_render(
        self, frame: np.ndarray, active: bool, dt: float
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        target = 1.0 if active else 0.0
        self.intensity += (target - self.intensity) * min(1.0, dt * 3.0)

        if active:
            self._burst_timer -= dt
            if self._burst_timer <= 0.0:
                self._spawn_burst(w, h)
                self._burst_timer = random.uniform(0.45, 0.78)

        if self.intensity < 0.01 and not self._sparks:
            self.intensity = 0.0
            return frame

        out = (frame.astype(np.float32) * (1.0 - 0.26 * self.intensity)).astype(np.uint8)
        glow = np.zeros_like(out)

        gravity = h * 0.42
        alive: List[_Spark] = []
        for s in self._sparks:
            prev_x, prev_y = s.x, s.y
            s.age += dt
            if s.age >= s.max_age:
                continue
            s.vx *= max(0.0, 1.0 - dt * 1.4)
            s.vy = s.vy * max(0.0, 1.0 - dt * 1.4) + gravity * dt
            s.x += s.vx * dt
            s.y += s.vy * dt
            alive.append(s)

            fade = max(0.0, 1.0 - s.age / s.max_age)
            twinkle = 0.75 + 0.25 * math.sin(s.age * 35.0)
            col = tuple(int(c * fade * twinkle) for c in s.color)
            tail_x = int(s.x - (s.x - prev_x) * 3.5)
            tail_y = int(s.y - (s.y - prev_y) * 3.5)
            cv2.line(glow, (tail_x, tail_y), (int(s.x), int(s.y)), col, max(1, int(s.size)), cv2.LINE_AA)
            cv2.circle(glow, (int(s.x), int(s.y)), max(1, int(s.size * 0.9)), (int(255 * fade), int(255 * fade), int(255 * fade)), -1)

        self._sparks = alive
        soft = cv2.GaussianBlur(glow, (11, 11), 0)
        out = cv2.add(out, soft)
        out = cv2.add(out, glow)
        return out


class ConfettiEffect:
    """Bonus iPhone Reaction (Two Peace Signs): Fluttering 3D confetti shower."""

    COLORS = [
        (60, 75, 255),    # Red
        (40, 215, 255),   # Yellow
        (255, 195, 50),   # Sky cyan
        (110, 225, 85),   # Green
        (205, 85, 255),   # Pink
        (255, 110, 140),  # Purple
        (50, 150, 255),   # Orange
    ]

    def __init__(self) -> None:
        self._pieces: List[_ConfettiPiece] = []
        self._spawn_acc: float = 0.0

    def _spawn(self, w: int, h: int) -> _ConfettiPiece:
        return _ConfettiPiece(
            x=random.uniform(w * 0.02, w * 0.98),
            y=random.uniform(-h * 0.12, -10.0),
            vx=random.uniform(-w * 0.08, w * 0.08),
            vy=random.uniform(h * 0.22, h * 0.44),
            w=random.uniform(8.0, 15.0),
            h=random.uniform(5.0, 9.0),
            angle=random.uniform(0.0, math.tau),
            spin=random.uniform(-4.5, 4.5),
            tumble=random.uniform(0.0, math.tau),
            tumble_speed=random.uniform(5.0, 11.0),
            color=random.choice(self.COLORS),
            age=0.0,
            max_age=random.uniform(3.0, 4.5),
        )

    def update_and_render(
        self, frame: np.ndarray, active: bool, dt: float
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        if active:
            self._spawn_acc += dt * 45.0
            while self._spawn_acc >= 1.0:
                self._spawn_acc -= 1.0
                if len(self._pieces) < 150:
                    self._pieces.append(self._spawn(w, h))

        if not self._pieces:
            return frame

        out = frame.copy()
        alive: List[_ConfettiPiece] = []
        for p in self._pieces:
            p.age += dt
            if p.age >= p.max_age or p.y > h + 30:
                continue
            p.angle += p.spin * dt
            p.tumble += p.tumble_speed * dt
            p.x += (p.vx + math.sin(p.age * 3.5 + p.tumble) * 35.0) * dt
            p.y += p.vy * dt
            alive.append(p)

            # Simulate 3D ribbon flip by foreshortening height with cos(tumble)
            ch = max(1.5, p.h * abs(math.cos(p.tumble)))
            cw = p.w
            ca, sa = math.cos(p.angle), math.sin(p.angle)
            corners = np.array(
                [[-cw * 0.5, -ch * 0.5], [cw * 0.5, -ch * 0.5], [cw * 0.5, ch * 0.5], [-cw * 0.5, ch * 0.5]],
                dtype=np.float32,
            )
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
            pts = (corners @ rot.T) + np.array([p.x, p.y], dtype=np.float32)
            cv2.fillConvexPoly(out, pts.astype(np.int32), p.color, cv2.LINE_AA)

        self._pieces = alive
        return out


class EffectsManager:
    """Orchestrates all iPhone-style effects with smooth cross-fades."""

    LABELS: Dict[str, str] = {
        "rain": "Jempol ke bawah -> HUJAN",
        "love": "Love -> LOVE",
        "laser": "Rock -> LASER DISKO",
        "fireworks": "Jempol ke atas -> KEMBANG API",
        "confetti": "Peace -> KONFETI",
    }

    def __init__(self) -> None:
        self.rain = RainEffect()
        self.love = LoveEffect()
        self.laser = LaserEffect()
        self.fireworks = FireworksEffect()
        self.confetti = ConfettiEffect()

    def needs_person_mask(self, active_gesture: Optional[str]) -> bool:
        """Only run person segmentation when laser/disco effect is active or fading."""
        return active_gesture == "laser" or self.laser.intensity > 0.01

    def render(
        self,
        frame: np.ndarray,
        active_gesture: Optional[str],
        dt: float,
        origin: Optional[Tuple[float, float]] = None,
        person_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        dt = min(max(dt, 1e-4), 0.1)
        out = frame
        out = self.laser.update_and_render(
            out, active_gesture == "laser", dt, person_mask=person_mask
        )
        out = self.rain.update_and_render(out, active_gesture == "rain", dt)
        out = self.fireworks.update_and_render(out, active_gesture == "fireworks", dt)
        out = self.confetti.update_and_render(out, active_gesture == "confetti", dt)
        out = self.love.update_and_render(out, active_gesture == "love", dt, origin=origin)
        return out
