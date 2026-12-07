"""Hand gesture detection for iPhone-style webcam effects.

Supports MediaPipe Hand Landmarker (21 normalized 3D landmarks per hand).
Core gestures (from references):
  - 'rain'  : Two thumbs down (2 jempol ke bawah)
  - 'love'  : Two-hand heart (tangan bentuk love)
  - 'laser' : Two rock-on hands (2 tangan rock / metal)

Bonus iPhone FaceTime Reaction gestures:
  - 'fireworks' : Two thumbs up (2 jempol ke atas)
  - 'confetti'  : Two peace / V signs (2 tangan peace)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


# MediaPipe Hand Landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# Standard MediaPipe hand bone connections for optional skeleton drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (0, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (5, 9), (9, 13), (13, 17),               # Palm
]


@dataclass
class GestureResult:
    """Output of a single frame's gesture analysis."""
    raw_gesture: Optional[str] = None
    active_gesture: Optional[str] = None
    origin: Optional[Tuple[float, float]] = None  # Pixel (x, y) anchor (e.g. heart center)
    hold_progress: float = 0.0                    # 0.0..1.0 while holding before trigger


def _pt(lm, idx: int, w: int, h: int) -> Tuple[float, float]:
    p = lm[idx]
    return (p.x * w, p.y * h)


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _hand_scale(lm, w: int, h: int) -> float:
    """Reference palm size in pixels for scale-invariant thresholds."""
    wrist = _pt(lm, WRIST, w, h)
    mid_mcp = _pt(lm, MIDDLE_MCP, w, h)
    idx_mcp = _pt(lm, INDEX_MCP, w, h)
    pinky_mcp = _pt(lm, PINKY_MCP, w, h)
    return max(
        _dist(wrist, mid_mcp),
        _dist(idx_mcp, pinky_mcp),
        1.0,
    )


def _finger_extended(lm, tip_i: int, pip_i: int, mcp_i: int, w: int, h: int) -> bool:
    wrist = _pt(lm, WRIST, w, h)
    mcp = _pt(lm, mcp_i, w, h)
    pip = _pt(lm, pip_i, w, h)
    tip = _pt(lm, tip_i, w, h)
    d_wrist_tip = _dist(wrist, tip)
    d_wrist_pip = _dist(wrist, pip)
    d_mcp_tip = _dist(mcp, tip)
    d_mcp_pip = _dist(mcp, pip)
    return (d_wrist_tip > d_wrist_pip * 1.12) and (d_mcp_tip > d_mcp_pip * 1.25)


def _finger_folded(lm, tip_i: int, pip_i: int, mcp_i: int, w: int, h: int) -> bool:
    wrist = _pt(lm, WRIST, w, h)
    mcp = _pt(lm, mcp_i, w, h)
    pip = _pt(lm, pip_i, w, h)
    tip = _pt(lm, tip_i, w, h)
    d_wrist_tip = _dist(wrist, tip)
    d_wrist_pip = _dist(wrist, pip)
    d_mcp_tip = _dist(mcp, tip)
    d_mcp_pip = _dist(mcp, pip)
    return (d_wrist_tip < d_wrist_pip * 1.12) or (d_mcp_tip < d_mcp_pip * 1.22)


def is_thumb_down(lm, w: int, h: int) -> bool:
    """Detect a single hand giving a clear thumbs-down gesture."""
    scale = _hand_scale(lm, w, h)

    # Non-thumb fingers should be curled/folded
    folded_count = sum([
        _finger_folded(lm, INDEX_TIP, INDEX_PIP, INDEX_MCP, w, h),
        _finger_folded(lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP, w, h),
        _finger_folded(lm, RING_TIP, RING_PIP, RING_MCP, w, h),
        _finger_folded(lm, PINKY_TIP, PINKY_PIP, PINKY_MCP, w, h),
    ])
    if folded_count < 3:
        return False

    thumb_mcp = _pt(lm, THUMB_MCP, w, h)
    thumb_ip = _pt(lm, THUMB_IP, w, h)
    thumb_tip = _pt(lm, THUMB_TIP, w, h)
    idx_mcp = _pt(lm, INDEX_MCP, w, h)

    # Thumb must be extended downward (y grows downward in image coordinates)
    dy = thumb_tip[1] - thumb_mcp[1]
    dx = abs(thumb_tip[0] - thumb_mcp[0])
    if dy <= 0.35 * scale:
        return False
    if thumb_tip[1] <= thumb_ip[1]:
        return False
    if dy < 0.65 * dx:
        return False

    # Thumb tip should sit below the curled fingers / knuckles
    other_ys = [
        _pt(lm, i, w, h)[1]
        for i in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP, INDEX_PIP, MIDDLE_PIP)
    ]
    if thumb_tip[1] < max(other_ys) - 0.10 * scale:
        return False
    if _dist(thumb_tip, idx_mcp) < 0.45 * scale:
        return False

    return True


def is_thumb_up(lm, w: int, h: int) -> bool:
    """Detect a single hand giving a clear thumbs-up gesture."""
    scale = _hand_scale(lm, w, h)

    folded_count = sum([
        _finger_folded(lm, INDEX_TIP, INDEX_PIP, INDEX_MCP, w, h),
        _finger_folded(lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP, w, h),
        _finger_folded(lm, RING_TIP, RING_PIP, RING_MCP, w, h),
        _finger_folded(lm, PINKY_TIP, PINKY_PIP, PINKY_MCP, w, h),
    ])
    if folded_count < 3:
        return False

    thumb_mcp = _pt(lm, THUMB_MCP, w, h)
    thumb_ip = _pt(lm, THUMB_IP, w, h)
    thumb_tip = _pt(lm, THUMB_TIP, w, h)
    idx_mcp = _pt(lm, INDEX_MCP, w, h)

    # Thumb must point clearly upward (smaller y)
    dy = thumb_mcp[1] - thumb_tip[1]
    dx = abs(thumb_tip[0] - thumb_mcp[0])
    if dy <= 0.35 * scale:
        return False
    if thumb_tip[1] >= thumb_ip[1]:
        return False
    if dy < 0.65 * dx:
        return False

    other_ys = [
        _pt(lm, i, w, h)[1]
        for i in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP, INDEX_PIP, MIDDLE_PIP)
    ]
    if thumb_tip[1] > min(other_ys) + 0.10 * scale:
        return False
    if _dist(thumb_tip, idx_mcp) < 0.45 * scale:
        return False

    return True


def is_rock(lm, w: int, h: int) -> bool:
    """Detect a single hand doing the rock-on / metal sign (\\m/)."""
    idx_ext = _finger_extended(lm, INDEX_TIP, INDEX_PIP, INDEX_MCP, w, h)
    pnk_ext = _finger_extended(lm, PINKY_TIP, PINKY_PIP, PINKY_MCP, w, h)
    mid_fold = _finger_folded(lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP, w, h)
    rng_fold = _finger_folded(lm, RING_TIP, RING_PIP, RING_MCP, w, h)

    if not (idx_ext and pnk_ext and mid_fold and rng_fold):
        return False

    # Ensure index and pinky point roughly upward
    idx_up = _pt(lm, INDEX_TIP, w, h)[1] < _pt(lm, INDEX_PIP, w, h)[1]
    pnk_up = _pt(lm, PINKY_TIP, w, h)[1] < _pt(lm, PINKY_PIP, w, h)[1]
    return idx_up and pnk_up


def is_peace(lm, w: int, h: int) -> bool:
    """Detect a single hand doing the peace / V sign."""
    scale = _hand_scale(lm, w, h)
    idx_ext = _finger_extended(lm, INDEX_TIP, INDEX_PIP, INDEX_MCP, w, h)
    mid_ext = _finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP, w, h)
    rng_fold = _finger_folded(lm, RING_TIP, RING_PIP, RING_MCP, w, h)
    pnk_fold = _finger_folded(lm, PINKY_TIP, PINKY_PIP, PINKY_MCP, w, h)

    if not (idx_ext and mid_ext and rng_fold and pnk_fold):
        return False

    idx_tip = _pt(lm, INDEX_TIP, w, h)
    mid_tip = _pt(lm, MIDDLE_TIP, w, h)
    idx_pip = _pt(lm, INDEX_PIP, w, h)
    mid_pip = _pt(lm, MIDDLE_PIP, w, h)

    # Both fingers pointing upward and visibly separated into a V
    if not (idx_tip[1] < idx_pip[1] and mid_tip[1] < mid_pip[1]):
        return False
    return _dist(idx_tip, mid_tip) > 0.22 * scale


def detect_two_hand_heart(
    hands: Sequence, w: int, h: int
) -> Optional[Tuple[float, float]]:
    """Detect a two-hand heart shape and return its pixel center (cx, cy)."""
    if len(hands) < 2:
        return None

    h1, h2 = hands[0], hands[1]
    s1 = _hand_scale(h1, w, h)
    s2 = _hand_scale(h2, w, h)
    avg_scale = 0.5 * (s1 + s2)

    idx1 = _pt(h1, INDEX_TIP, w, h)
    idx2 = _pt(h2, INDEX_TIP, w, h)
    thb1 = _pt(h1, THUMB_TIP, w, h)
    thb2 = _pt(h2, THUMB_TIP, w, h)
    w1 = _pt(h1, WRIST, w, h)
    w2 = _pt(h2, WRIST, w, h)

    # Index tips touch/nearly touch at top; thumb tips touch/nearly touch at bottom
    d_idx = _dist(idx1, idx2)
    d_thb = _dist(thb1, thb2)
    if d_idx > 0.95 * avg_scale or d_thb > 0.95 * avg_scale:
        return None

    # Wrists should be separated so hands form a heart loop rather than stacking
    if _dist(w1, w2) < 0.70 * avg_scale:
        return None

    # Thumb tips must sit noticeably below index tips (y grows downward)
    avg_idx_y = 0.5 * (idx1[1] + idx2[1])
    avg_thb_y = 0.5 * (thb1[1] + thb2[1])
    if (avg_thb_y - avg_idx_y) < 0.25 * avg_scale:
        return None

    # Index PIPs/DIPs should form the upper arch (not both hands pointing straight down)
    idx_dip1 = _pt(h1, INDEX_DIP, w, h)
    idx_dip2 = _pt(h2, INDEX_DIP, w, h)
    avg_arch_y = 0.5 * (idx_dip1[1] + idx_dip2[1])
    if avg_arch_y > avg_thb_y - 0.15 * avg_scale:
        return None

    # Reject if either hand is clearly thumbs-down or rock
    if is_thumb_down(h1, w, h) or is_thumb_down(h2, w, h):
        return None

    cx = 0.25 * (idx1[0] + idx2[0] + thb1[0] + thb2[0])
    cy = 0.25 * (idx1[1] + idx2[1] + thb1[1] + thb2[1])
    return (cx, cy)


def classify_hands(
    hands: Sequence, w: int, h: int
) -> Tuple[Optional[str], Optional[Tuple[float, float]]]:
    """Classify the raw gesture for the current frame.

    Returns (gesture_name_or_None, origin_xy_or_None).
    """
    if len(hands) < 2:
        return (None, None)

    h1, h2 = hands[0], hands[1]

    # 1. Two-hand Heart -> LOVE
    heart_center = detect_two_hand_heart(hands, w, h)
    if heart_center is not None:
        return ("love", heart_center)

    # 2. Two Rock-On -> LASER / DISKO
    if is_rock(h1, w, h) and is_rock(h2, w, h):
        return ("laser", (w * 0.5, h * 0.35))

    # 3. Two Thumbs Down -> HUJAN
    if is_thumb_down(h1, w, h) and is_thumb_down(h2, w, h):
        return ("rain", (w * 0.5, h * 0.12))

    # 4. Bonus: Two Thumbs Up -> KEMBANG API
    if is_thumb_up(h1, w, h) and is_thumb_up(h2, w, h):
        return ("fireworks", (w * 0.5, h * 0.45))

    # 5. Bonus: Two Peace Signs -> KONFETI
    if is_peace(h1, w, h) and is_peace(h2, w, h):
        return ("confetti", (w * 0.5, h * 0.20))

    return (None, None)


class GestureTracker:
    """Smooths raw per-frame gesture detections with iPhone-style hold & linger.

    - Requires holding a gesture briefly (`hold_seconds`) before activating so
      passing hand movements don't misfire.
    - Tolerates short landmark dropouts (`dropout_grace`) so single-frame
      tracking blips don't break a hold.
    - Keeps the triggered effect active for `linger_seconds` after release so
      effects finish gracefully (like iPhone FaceTime Reactions).
    """

    def __init__(
        self,
        hold_seconds: float = 0.25,
        linger_seconds: float = 2.8,
        dropout_grace: float = 0.14,
    ) -> None:
        self.hold_seconds = hold_seconds
        self.linger_seconds = linger_seconds
        self.dropout_grace = dropout_grace

        self._candidate: Optional[str] = None
        self._candidate_start: float = 0.0
        self._candidate_last_seen: float = 0.0

        self._active: Optional[str] = None
        self._active_until: float = 0.0
        self._origin: Optional[Tuple[float, float]] = None

    def trigger_manual(
        self, gesture: str, origin: Optional[Tuple[float, float]] = None, now: Optional[float] = None
    ) -> None:
        """Manually activate an effect (e.g. from keyboard shortcuts 1-5)."""
        t = time.monotonic() if now is None else now
        self._active = gesture
        self._active_until = t + self.linger_seconds + 1.0
        self._origin = origin

    def clear(self) -> None:
        self._candidate = None
        self._active = None
        self._active_until = 0.0
        self._origin = None

    def update(
        self,
        hands: Sequence,
        w: int,
        h: int,
        now: Optional[float] = None,
    ) -> GestureResult:
        t = time.monotonic() if now is None else now
        raw, origin = classify_hands(hands, w, h)

        hold_progress = 0.0

        if raw is not None:
            if raw == self._candidate:
                self._candidate_last_seen = t
            else:
                self._candidate = raw
                self._candidate_start = t
                self._candidate_last_seen = t

            held = t - self._candidate_start
            hold_progress = min(1.0, held / max(self.hold_seconds, 1e-4))

            if held >= self.hold_seconds:
                self._active = raw
                self._active_until = t + self.linger_seconds
                if origin is not None:
                    self._origin = origin
            elif raw == self._active and origin is not None:
                # Smoothly track hand position while gesture stays active
                self._origin = origin
                self._active_until = t + self.linger_seconds
        else:
            # Drop candidate only after grace window
            if self._candidate is not None and (t - self._candidate_last_seen) > self.dropout_grace:
                self._candidate = None

        # Expire active effect after linger time
        if self._active is not None and t > self._active_until:
            self._active = None

        return GestureResult(
            raw_gesture=raw,
            active_gesture=self._active,
            origin=self._origin,
            hold_progress=hold_progress,
        )
