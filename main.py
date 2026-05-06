"""
main.py
-------
Entry point for the Multimodal Driver State & Intention Detection system.

Usage:
    python main.py [--camera 0] [--width 1280] [--height 720] [--no-audio]

Controls:
    Q  →  quit
    S  →  save current frame as screenshot
"""

import argparse
import sys
import time
import logging
import cv2
import mediapipe as mp

from emotion      import detect_emotion
from drowsiness   import detect_drowsiness
from head_pose    import detect_head_pose
from audio        import start_audio_stream, stop_audio_stream, get_audio_level
from fusion       import fuse
from utils        import FPSCounter, draw_hud, beep_alert

# ── Logging setup ─────────────────────────────────────────────────
logging.basicConfig(
    filename="driver_log.txt",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── MediaPipe Face Mesh setup ─────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh


def parse_args():
    parser = argparse.ArgumentParser(description="Driver State Detection")
    parser.add_argument("--camera",   type=int,   default=0,    help="Camera index (default 0)")
    parser.add_argument("--width",    type=int,   default=1280, help="Frame width")
    parser.add_argument("--height",   type=int,   default=720,  help="Frame height")
    parser.add_argument("--no-audio", action="store_true",      help="Disable microphone")
    parser.add_argument("--video",    type=str,   default=None,  help="Use video file instead of camera")
    return parser.parse_args()


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        return cap

    if sys.platform == "darwin":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap

    return cap


def main():
    args = parse_args()

    source_desc = args.video if args.video else f"camera index {args.camera}"
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = _open_camera(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open {source_desc}.")
        if args.video:
            print("[ERROR] Verify the video path is correct and the file is accessible.")
        else:
            print("[ERROR] Try a different camera index with --camera or use --video <file> to run from a video.")
            if sys.platform == "darwin":
                print("[ERROR] On macOS, allow Camera access for Terminal or VS Code in System Settings → Privacy & Security → Camera.")
        sys.exit(1)

    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Input opened: {source_desc} ({actual_w}x{actual_h})")

    if not args.no_audio:
        start_audio_stream()
        print("[INFO] Microphone stream started.")
    else:
        print("[INFO] Audio disabled.")

    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    fps_counter = FPSCounter(smoothing=20)

    emotion       = "neutral"
    drowsy_status = "ALERT"
    ear           = 0.0
    head_dir      = "CENTER"
    audio_level   = "LOW"
    audio_status  = "CALM"

    _last_log_time = 0.0
    LOG_INTERVAL   = 5.0

    print("[INFO] Starting main loop. Press Q to quit, S to save screenshot.")

    while True:
        ret, frame = cap.read()
        if not ret:
            if args.video:
                print("[INFO] Video ended.")
                break
            print("[WARN] Frame grab failed – retrying…")
            time.sleep(0.05)
            continue

        fps = fps_counter.tick()
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        face_found = results.multi_face_landmarks is not None

        if face_found:
            face_lm = results.multi_face_landmarks[0]
            emotion = detect_emotion(frame)
            drowsy_status, ear = detect_drowsiness(face_lm, w, h)
            head_dir, _, _ = detect_head_pose(face_lm, w, h)

        if not args.no_audio:
            audio_level, audio_status, _ = get_audio_level()

        fusion_result = fuse(emotion, drowsy_status, head_dir, audio_status)

        if fusion_result.risk_level in ("HIGH", "CRITICAL"):
            beep_alert()

        frame = draw_hud(
            frame,
            emotion,
            drowsy_status,
            ear,
            head_dir,
            audio_level,
            audio_status,
            fusion_result,
            fps,
        )

        if not face_found:
            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (actual_w // 2 - 140, actual_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("Driver State Monitor", frame)

        now = time.time()
        if now - _last_log_time >= LOG_INTERVAL:
            log.info(
                "EMOTION=%s | DROWSY=%s | EAR=%.2f | HEAD=%s | "
                "AUDIO=%s | RISK=%s | INTENTION=%s",
                emotion,
                drowsy_status,
                ear,
                head_dir,
                audio_status,
                fusion_result.risk_level,
                fusion_result.intention,
            )
            _last_log_time = now

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Quit requested.")
            break
        elif key == ord("s"):
            fname = f"screenshot_{int(time.time())}.png"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Screenshot saved: {fname}")

    stop_audio_stream()
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()
    print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
