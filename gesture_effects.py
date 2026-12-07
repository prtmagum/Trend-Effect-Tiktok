"""iPhone / TikTok-style Hand Gesture Camera Effects for Laptop (Python).

Core gestures (2 hands):
  - Jempol ke bawah (2 thumbs down) -> Hujan + Awan Badai
  - Tangan bentuk Love (2-hand heart) -> Hati 3D Melayang
  - Rock / Metal (2 rock-on hands) -> Laser Disko Neon

Bonus gestures (2 hands):
  - Jempol ke atas (2 thumbs up) -> Kembang Api
  - Peace / V (2 peace signs) -> Konfeti

Keyboard controls:
  q / ESC : Keluar
  c       : Ganti kamera (Laptop <-> DroidCam)
  t       : Putar orientasi kamera 90 derajat (jika HP miring)
  l       : Toggle garis skeleton tangan (seperti referensi 1 vs bersih iPhone)
  h       : Toggle teks panduan (HUD)
  m       : Toggle mirror kamera
  r       : Rekam / stop rekam video MP4 (tanpa HUD)
  1 - 5   : Uji coba efek manual (1=Hujan, 2=Love, 3=Laser, 4=Kembang Api, 5=Konfeti)
  0/Space : Bersihkan efek
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from effects import EffectsManager
from gestures import HAND_CONNECTIONS, GestureTracker

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
SEG_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
DEFAULT_SEG_MODEL_PATH = Path(__file__).resolve().parent / "models" / "selfie_segmenter.tflite"
WINDOW_TITLE = "Efek Gestur iPhone / TikTok (q = keluar)"


def list_v4l2_cameras() -> List[Tuple[int, str]]:
    """Return sorted list of (index, human_name) for Linux /dev/video* devices."""
    sys_dir = Path("/sys/class/video4linux")
    if not sys_dir.exists():
        return []
    devices: List[Tuple[int, str]] = []
    for entry in sys_dir.iterdir():
        m = re.fullmatch(r"video(\d+)", entry.name)
        if not m:
            continue
        idx = int(m.group(1))
        name_file = entry / "name"
        name = name_file.read_text(errors="ignore").strip() if name_file.exists() else f"Camera {idx}"
        devices.append((idx, name))
    devices.sort(key=lambda item: item[0])
    return devices


def find_droidcam_index() -> Optional[int]:
    """Find the /dev/video* index belonging to DroidCam, if connected."""
    for idx, name in list_v4l2_cameras():
        if "droidcam" in name.lower():
            return idx
    return None


def open_camera(source: Union[int, str], width: int, height: int) -> cv2.VideoCapture:
    """Open a webcam index or stream URL and request preferred resolution."""
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def rotate_frame(frame: np.ndarray, angle: int) -> np.ndarray:
    angle = angle % 360
    if angle == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def ensure_model(model_path: Path, url: str = MODEL_URL, min_bytes: int = 100_000) -> Path:
    """Download a MediaPipe model file if missing."""
    if model_path.exists() and model_path.stat().st_size > min_bytes:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mengunduh model MediaPipe ke {model_path} ...")
    urllib.request.urlretrieve(url, str(model_path))
    print("[INFO] Model berhasil diunduh.")
    return model_path


def draw_hand_skeleton(frame: np.ndarray, hands) -> None:
    """Draw green bones & red landmark dots like referensi 1."""
    h, w = frame.shape[:2]
    for lm in hands:
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (60, 235, 90), 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(frame, (px, py), 4, (30, 40, 245), -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 4, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    active_gesture: Optional[str],
    hold_progress: float,
    fps: float,
    show_landmarks: bool,
    recording: bool,
    camera_label: str = "",
) -> None:
    """Draw a sleek translucent HUD bar at the bottom + status pill at top."""
    h, w = frame.shape[:2]

    # Bottom caption pill
    if active_gesture and active_gesture in EffectsManager.LABELS:
        main_text = EffectsManager.LABELS[active_gesture]
        accent = (80, 230, 255)
    else:
        main_text = "Gestur 2 tangan: Jempol Bawah | Love | Rock | Jempol Atas | Peace"
        accent = (240, 240, 240)

    sub_text = "[C] Ganti Cam  [T] Putar  [L] Skeleton  [H] HUD  [M] Mirror  [R] Rekam  [Q] Keluar"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.46, min(0.76, w / 960.0))
    sub_scale = max(0.35, min(0.48, w / 1500.0))

    bar_h = int(max(56, h * 0.115))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.58, frame, 0.42, 0, frame)

    # Hold progress thin indicator line along top of bottom bar
    if 0.02 < hold_progress < 1.0:
        prog_w = int(w * hold_progress)
        cv2.rectangle(frame, (0, h - bar_h), (prog_w, h - bar_h + 4), (90, 220, 255), -1)

    (tw, th), _ = cv2.getTextSize(main_text, font, font_scale, 2)
    tx = max(12, (w - tw) // 2)
    ty = h - bar_h + int(bar_h * 0.48)
    cv2.putText(frame, main_text, (tx, ty), font, font_scale, accent, 2, cv2.LINE_AA)

    (sw, _), _ = cv2.getTextSize(sub_text, font, sub_scale, 1)
    sx = max(12, (w - sw) // 2)
    sy = h - int(bar_h * 0.18)
    cv2.putText(frame, sub_text, (sx, sy), font, sub_scale, (190, 195, 205), 1, cv2.LINE_AA)

    # Top-left small status chip
    status = f"FPS {fps:4.1f}"
    if camera_label:
        status += f" | {camera_label}"
    if show_landmarks:
        status += " | SKELETON"
    cv2.putText(frame, status, (14, 28), font, 0.50, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(frame, status, (14, 28), font, 0.50, (235, 240, 245), 1, cv2.LINE_AA)

    # Top-right REC indicator
    if recording:
        rec_x = w - 88
        cv2.circle(frame, (rec_x, 22), 7, (35, 35, 245), -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (rec_x + 14, 28), font, 0.58, (35, 35, 245), 2, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Efek gestur tangan ala iPhone / TikTok untuk kamera laptop atau DroidCam."
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="0",
        help="Index webcam (mis. 0, 2) atau URL stream DroidCam (mis. http://192.168.1.5:4747/video)",
    )
    parser.add_argument(
        "--droidcam",
        action="store_true",
        help="Otomatis pilih device kamera DroidCam (/dev/video*)",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Tampilkan daftar kamera yang terdeteksi lalu keluar",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        default=0,
        choices=[0, 90, 180, 270],
        help="Putar video kamera searah jarum jam (0/90/180/270)",
    )
    parser.add_argument("--video", type=str, default=None, help="Opsional: proses file video sebagai input")
    parser.add_argument("--output", type=str, default=None, help="Opsional: simpan hasil video ke file MP4")
    parser.add_argument("--width", type=int, default=960, help="Lebar resolusi kamera (default: 960)")
    parser.add_argument("--height", type=int, default=540, help="Tinggi resolusi kamera (default: 540)")
    parser.add_argument("--landmarks", action="store_true", help="Tampilkan garis skeleton tangan sejak awal")
    parser.add_argument("--no-hud", action="store_true", help="Sembunyikan teks HUD sejak awal")
    parser.add_argument("--no-mirror", action="store_true", help="Matikan mirror kamera")
    parser.add_argument("--headless", action="store_true", help="Proses video tanpa membuka jendela (untuk --video + --output)")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Path file hand_landmarker.task")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    available_cams = list_v4l2_cameras()
    if args.list_cameras:
        if not available_cams:
            print("Tidak ada device /dev/video* yang terdeteksi.")
        else:
            print("Kamera terdeteksi:")
            for idx, name in available_cams:
                tag = "  <-- DroidCam" if "droidcam" in name.lower() else ""
                print(f"  --camera {idx}  : /dev/video{idx} ({name}){tag}")
        return 0

    model_path = ensure_model(Path(args.model), MODEL_URL, min_bytes=1_000_000)
    seg_model_path = ensure_model(DEFAULT_SEG_MODEL_PATH, SEG_MODEL_URL, min_bytes=100_000)

    # Build camera cycle list (deduplicate metadata nodes by keeping working cameras)
    cam_source: Union[int, str]
    cam_label = ""
    rotation = args.rotate

    if args.video:
        cap = cv2.VideoCapture(args.video)
        mirror = False
        cam_source = args.video
        cam_label = Path(args.video).name
    else:
        if args.droidcam:
            dc_idx = find_droidcam_index()
            if dc_idx is None:
                print("[ERROR] Device DroidCam tidak ditemukan di /dev/video*.")
                print("        Pastikan DroidCam Client sudah terhubung, lalu cek dengan: ./run.sh --list-cameras")
                return 1
            cam_source = dc_idx
        elif args.camera.isdigit():
            cam_source = int(args.camera)
        else:
            cam_source = args.camera

        cap = open_camera(cam_source, args.width, args.height)
        mirror = not args.no_mirror
        if isinstance(cam_source, int):
            name_map = dict(available_cams)
            short_name = name_map.get(cam_source, f"Cam {cam_source}").split(":")[0][:22]
            cam_label = f"CAM {cam_source}: {short_name}"
        else:
            cam_label = "STREAM"

    if not cap.isOpened():
        src = args.video if args.video else f"kamera {cam_source}"
        print(f"[ERROR] Gagal membuka {src}. Pastikan kamera/DroidCam terhubung dan tidak dipakai aplikasi lain.")
        return 1

    # Initialize MediaPipe Hand Landmarker
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.50,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    # Initialize Selfie Segmenter (only invoked during laser/disco effect so lasers stay behind person)
    seg_options = mp_vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(seg_model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        output_category_mask=False,
        output_confidence_masks=True,
    )
    segmenter = mp_vision.ImageSegmenter.create_from_options(seg_options)
    smooth_mask: Optional[np.ndarray] = None

    tracker = GestureTracker(hold_seconds=0.25, linger_seconds=2.8)
    effects = EffectsManager()

    show_landmarks = args.landmarks
    show_hud = not args.no_hud

    writer: Optional[cv2.VideoWriter] = None
    record_path: Optional[str] = args.output
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if video_fps < 5.0 or video_fps > 120.0:
        video_fps = 30.0

    def start_writer(path: str, frame_shape) -> cv2.VideoWriter:
        fh, fw = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(path, fourcc, 30.0 if not args.video else video_fps, (fw, fh))

    print("=" * 60)
    print("  Efek Gestur Ala iPhone / TikTok Siap!")
    print("  Gestur 2 Tangan:")
    print("    - 2 Jempol ke Bawah -> HUJAN + AWAN BADAI")
    print("    - Tangan Bentuk Love -> HATI 3D MELAYANG")
    print("    - 2 Tangan Rock      -> LASER DISKO NEON")
    print("    - 2 Jempol ke Atas   -> KEMBANG API (bonus)")
    print("    - 2 Tangan Peace     -> KONFETI (bonus)")
    print("  Tombol: [C] Ganti Cam | [T] Putar 90° | [L] Skeleton | [H] HUD | [M] Mirror | [R] Rekam | [1-5] Tes | [Q] Keluar")
    print(f"  Kamera aktif: {cam_label}")
    print("=" * 60)

    prev_time = time.monotonic()
    fps_smooth = 30.0
    frame_idx = 0
    last_ts_ms = -1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if rotation:
                frame = rotate_frame(frame, rotation)
            if mirror:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            now = time.monotonic()
            if args.video:
                dt = 1.0 / video_fps
                ts_ms = int(frame_idx * 1000.0 / video_fps)
                sim_now = frame_idx / video_fps
            else:
                dt = max(1e-4, now - prev_time)
                prev_time = now
                fps_smooth = fps_smooth * 0.9 + (1.0 / dt) * 0.1
                ts_ms = int(now * 1000)
                sim_now = now

            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            # Detect hands
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection = landmarker.detect_for_video(mp_image, ts_ms)
            hands = detection.hand_landmarks

            # Classify & smooth gestures
            g_res = tracker.update(hands, w, h, now=sim_now)

            # Segment person ONLY during laser/disco effect so lasers render behind the person
            person_mask: Optional[np.ndarray] = None
            if effects.needs_person_mask(g_res.active_gesture):
                # Selfie segmenter runs internally at 256x256; feeding 320px-wide RGB is much faster
                seg_w = min(320, w)
                seg_h = max(64, int(round(h * (seg_w / w))))
                rgb_small = cv2.resize(rgb, (seg_w, seg_h), interpolation=cv2.INTER_LINEAR)
                mp_seg_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
                seg_res = segmenter.segment_for_video(mp_seg_img, ts_ms)
                if seg_res.confidence_masks:
                    raw_mask = seg_res.confidence_masks[0].numpy_view().squeeze().astype(np.float32)
                    if smooth_mask is not None and smooth_mask.shape == raw_mask.shape:
                        smooth_mask = smooth_mask * 0.25 + raw_mask * 0.75
                    else:
                        smooth_mask = raw_mask.copy()
                    person_mask = smooth_mask
            else:
                smooth_mask = None

            # Render visual effects
            out = effects.render(
                frame,
                active_gesture=g_res.active_gesture,
                dt=dt,
                origin=g_res.origin,
                person_mask=person_mask,
            )

            # Optional hand landmark skeleton (like referensi 1)
            if show_landmarks and hands:
                draw_hand_skeleton(out, hands)

            # Record clean video frame (before HUD overlay)
            if record_path and writer is None:
                writer = start_writer(record_path, out.shape)
                print(f"[REC] Mulai merekam ke: {record_path}")
            if writer is not None:
                writer.write(out)

            if not args.headless:
                display = out.copy() if writer is not None else out
                if show_hud:
                    draw_hud(
                        display,
                        active_gesture=g_res.active_gesture,
                        hold_progress=g_res.hold_progress,
                        fps=fps_smooth,
                        show_landmarks=show_landmarks,
                        recording=(writer is not None),
                        camera_label=cam_label,
                    )
                cv2.imshow(WINDOW_TITLE, display)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # q or ESC
                    break
                elif key in (ord("c"), ord("C")) and not args.video and isinstance(cam_source, int):
                    # Switch to the next working camera device (e.g. Laptop <-> DroidCam)
                    cams_now = list_v4l2_cameras()
                    indices = [idx for idx, _ in cams_now]
                    if cam_source not in indices:
                        indices.insert(0, cam_source)
                    start_pos = indices.index(cam_source)
                    for step in range(1, len(indices)):
                        cand = indices[(start_pos + step) % len(indices)]
                        test_cap = open_camera(cand, args.width, args.height)
                        ok_test, _ = test_cap.read() if test_cap.isOpened() else (False, None)
                        if ok_test:
                            cap.release()
                            cap = test_cap
                            cam_source = cand
                            name_map = dict(cams_now)
                            short_name = name_map.get(cand, f"Cam {cand}").split(":")[0][:22]
                            cam_label = f"CAM {cand}: {short_name}"
                            print(f"[INFO] Pindah kamera ke: {cam_label}")
                            break
                        test_cap.release()
                elif key in (ord("t"), ord("T")):
                    rotation = (rotation + 90) % 360
                    print(f"[INFO] Rotasi kamera: {rotation}°")
                elif key in (ord("l"), ord("L")):
                    show_landmarks = not show_landmarks
                elif key in (ord("h"), ord("H")):
                    show_hud = not show_hud
                elif key in (ord("m"), ord("M")):
                    mirror = not mirror
                elif key in (ord("r"), ord("R")):
                    if writer is None:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        record_path = f"rekaman_{stamp}.mp4"
                        writer = start_writer(record_path, out.shape)
                        print(f"[REC] Mulai merekam ke: {record_path}")
                    else:
                        writer.release()
                        writer = None
                        print(f"[REC] Rekaman disimpan: {record_path}")
                        record_path = None
                elif key == ord("1"):
                    tracker.trigger_manual("rain", (w * 0.5, h * 0.12), now=sim_now)
                elif key == ord("2"):
                    tracker.trigger_manual("love", (w * 0.5, h * 0.62), now=sim_now)
                elif key == ord("3"):
                    tracker.trigger_manual("laser", (w * 0.5, h * 0.35), now=sim_now)
                elif key == ord("4"):
                    tracker.trigger_manual("fireworks", (w * 0.5, h * 0.45), now=sim_now)
                elif key == ord("5"):
                    tracker.trigger_manual("confetti", (w * 0.5, h * 0.20), now=sim_now)
                elif key in (ord("0"), ord(" ")):
                    tracker.clear()

                # Also exit cleanly if user clicks window X button
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if writer is not None:
            writer.release()
            if record_path:
                print(f"[REC] Rekaman disimpan: {record_path}")
        cap.release()
        landmarker.close()
        segmenter.close()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
