import os
from typing import Callable
from uuid import uuid4
import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
ProgressCallback = Callable[[int, str], None]


def calculate_angle(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    """Computes interior joint angle (0-180 deg) at vertex B using vector dot product."""
    ba = np.array(a, dtype=np.float32) - np.array(b, dtype=np.float32)
    bc = np.array(c, dtype=np.float32) - np.array(b, dtype=np.float32)
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return round(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))), 1)


def _pick_dominant_side(landmarks) -> str:
    """Selects LEFT or RIGHT landmarks based on higher camera-facing visibility."""
    left_vis = (
        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].visibility
        + landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].visibility
        + landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].visibility
    )
    right_vis = (
        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].visibility
        + landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].visibility
        + landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].visibility
    )
    return "LEFT" if left_vis >= right_vis else "RIGHT"


def _evaluate_frame_biomechanics(landmarks, frame_w: int, frame_h: int, exercise: str) -> dict:
    """Extracts pixel coordinates and evaluates joint angles for the chosen lift."""
    side = _pick_dominant_side(landmarks)

    def pt(name: str) -> tuple[float, float]:
        lm = landmarks[getattr(mp_pose.PoseLandmark, f"{side}_{name}").value]
        return (lm.x * frame_w, lm.y * frame_h)

    shoulder = pt("SHOULDER")
    elbow = pt("ELBOW")
    wrist = pt("WRIST")
    hip = pt("HIP")
    knee = pt("KNEE")
    ankle = pt("ANKLE")

    knee_angle = calculate_angle(hip, knee, ankle)
    hip_angle = calculate_angle(shoulder, hip, knee)
    elbow_angle = calculate_angle(shoulder, elbow, wrist)

    if "Squat" in exercise:
        primary_angle = knee_angle
        hud_text = f"Knee: {knee_angle} deg | Hip: {hip_angle} deg"
        in_range = 65 <= knee_angle <= 105
    elif "Deadlift" in exercise:
        primary_angle = hip_angle
        hud_text = f"Hip Hinge: {hip_angle} deg | Knee: {knee_angle} deg"
        in_range = 75 <= hip_angle <= 175
    elif "Overhead" in exercise:
        primary_angle = elbow_angle
        hud_text = f"Elbow: {elbow_angle} deg | Torso-Hip: {hip_angle} deg"
        in_range = 70 <= elbow_angle <= 178 and hip_angle >= 155
    else:  # Bench Press / Push-Up
        primary_angle = elbow_angle
        hud_text = f"Elbow: {elbow_angle} deg"
        in_range = 70 <= elbow_angle <= 175

    return {
        "side": side,
        "points": {
            "shoulder": shoulder,
            "elbow": elbow,
            "wrist": wrist,
            "hip": hip,
            "knee": knee,
            "ankle": ankle,
        },
        "knee_angle": knee_angle,
        "hip_angle": hip_angle,
        "elbow_angle": elbow_angle,
        "primary_angle": primary_angle,
        "hud_text": hud_text,
        "in_range": in_range,
    }


def _draw_overlay(frame: np.ndarray, metrics: dict, rep_count: int | None = None) -> np.ndarray:
    """Draws clean monochrome skeleton lines and a dark telemetry HUD onto the frame."""
    pts = {k: (int(v[0]), int(v[1])) for k, v in metrics["points"].items()}
    line_color = (245, 245, 245) if metrics["in_range"] else (60, 175, 250)

    bones = [
        ("shoulder", "elbow"),
        ("elbow", "wrist"),
        ("shoulder", "hip"),
        ("hip", "knee"),
        ("knee", "ankle"),
    ]
    for start, end in bones:
        cv2.line(frame, pts[start], pts[end], (24, 24, 27), 4, cv2.LINE_AA)
        cv2.line(frame, pts[start], pts[end], line_color, 2, cv2.LINE_AA)

    for joint in pts.values():
        cv2.circle(frame, joint, 5, (24, 24, 27), -1, cv2.LINE_AA)
        cv2.circle(frame, joint, 3, line_color, -1, cv2.LINE_AA)

    banner = metrics["hud_text"] if rep_count is None else f"Reps: {rep_count} | {metrics['hud_text']}"
    cv2.rectangle(frame, (10, 10), (min(frame.shape[1] - 10, 440), 44), (24, 24, 27), -1)
    cv2.putText(frame, banner, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (250, 250, 250), 1, cv2.LINE_AA)
    return frame


def _generate_coaching_summary(exercise: str, min_angle: float, max_angle: float, reps: int | None) -> str:
    prefix = f"Detected {reps} rep(s). " if reps is not None else "Static frame audit: "
    if "Squat" in exercise:
        if min_angle <= 95:
            return f"{prefix}Full depth reached (min knee flexion {min_angle}°). Keep bracing your core and driving knees out on ascent."
        return f"{prefix}Min knee angle was {min_angle}° (above parallel). Sit back between your hips to reach ~90° knee flexion."
    if "Deadlift" in exercise:
        if min_angle < 65:
            return f"{prefix}Deep hip hinge ({min_angle}°). Keep lats engaged and avoid letting hips rise faster than your chest."
        return f"{prefix}Hip hinge range {min_angle}°–{max_angle}°. Keep the bar close to your shins and finish with glute lockout."
    if "Overhead" in exercise:
        if max_angle >= 165:
            return f"{prefix}Strong overhead lockout ({max_angle}°). Keep ribs tucked down to prevent lower-back hyperextension."
        return f"{prefix}Max elbow extension reached {max_angle}°. Press head slightly forward at the top for full vertical lockout."
    if min_angle <= 90:
        return f"{prefix}Solid bottom depth ({min_angle}° elbow flexion). Maintain ~45° elbow tuck to protect shoulder joints."
    return f"{prefix}Min elbow angle was {min_angle}°. Lower with a controlled eccentric tempo to increase chest and tricep stretch."


def _scale_dimensions(orig_w: int, orig_h: int, max_edge: int = 640) -> tuple[int, int]:
    longest = max(orig_w, orig_h)
    if longest <= max_edge:
        return orig_w, orig_h
    scale = max_edge / float(longest)
    return int(orig_w * scale), int(orig_h * scale)


def analyze_workout_media(
    raw_file_path: str,
    exercise_name: str,
    output_dir: str,
    on_progress: ProgressCallback | None = None,
) -> tuple[str | None, str, dict | None]:
    """Processes an image or video and returns (annotated_rel_path, feedback, structured_metrics)."""
    def report(pct: int, msg: str) -> None:
        if on_progress:
            on_progress(pct, msg)

    ext = os.path.splitext(raw_file_path)[1].lower()
    is_image = ext in {".jpg", ".jpeg", ".png", ".webp"}

    if is_image:
        report(25, "Decoding image & running MediaPipe Pose...")
        image = cv2.imread(raw_file_path)
        if image is None:
            return None, "Could not decode the uploaded image.", None

        orig_h, orig_w = image.shape[:2]
        w, h = _scale_dimensions(orig_w, orig_h, max_edge=960)
        if (w, h) != (orig_w, orig_h):
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)

        with mp_pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.5) as pose:
            results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if not results.pose_landmarks:
                return None, "No lifter detected. Ensure your full body is visible in good lighting.", None
            report(75, "Calculating joint angles & drawing skeleton...")
            metrics = _evaluate_frame_biomechanics(results.pose_landmarks.landmark, w, h, exercise_name)
            annotated = _draw_overlay(image.copy(), metrics)

        out_name = f"annotated_{uuid4().hex[:10]}.jpg"
        cv2.imwrite(os.path.join(output_dir, out_name), annotated)
        report(100, "Completed")

        feedback = _generate_coaching_summary(exercise_name, metrics["primary_angle"], metrics["primary_angle"], None)
        telemetry = {
            "media_type": "image",
            "exercise": exercise_name,
            "dominant_side": metrics["side"],
            "reps": None,
            "min_primary_angle": metrics["primary_angle"],
            "max_primary_angle": metrics["primary_angle"],
            "knee_angle": metrics["knee_angle"],
            "hip_angle": metrics["hip_angle"],
            "elbow_angle": metrics["elbow_angle"],
            "in_range_pct": 100.0 if metrics["in_range"] else 0.0,
            "frames_analyzed": 1,
            "coaching_summary": feedback,
        }
        return f"uploads/{out_name}", feedback, telemetry

    # Video pipeline
    report(10, "Opening video stream & calibrating frame rate...")
    cap = cv2.VideoCapture(raw_file_path)
    if not cap.isOpened():
        return None, "Could not open the uploaded video.", None

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w, h = _scale_dimensions(orig_w, orig_h, max_edge=640)

    stride = max(1, round(orig_fps / 12.0))
    out_fps = orig_fps / stride
    est_sampled = max(1, total_raw_frames // stride) if total_raw_frames > 0 else 0

    out_name = f"annotated_{uuid4().hex[:10]}.webm"
    out_abs = os.path.join(output_dir, out_name)
    writer = cv2.VideoWriter(out_abs, cv2.VideoWriter_fourcc(*"vp80"), out_fps, (w, h))

    angles_seen: list[float] = []
    in_range_frames = 0
    dominant_side = "RIGHT"
    rep_count = 0
    stage = "TOP"
    raw_idx = 0
    sampled_idx = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            raw_idx += 1
            if raw_idx % stride != 0:
                continue

            sampled_idx += 1
            if (w, h) != (orig_w, orig_h):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.pose_landmarks:
                metrics = _evaluate_frame_biomechanics(results.pose_landmarks.landmark, w, h, exercise_name)
                dominant_side = metrics["side"]
                ang = metrics["primary_angle"]
                angles_seen.append(ang)
                if metrics["in_range"]:
                    in_range_frames += 1

                if ang < 105:
                    stage = "BOTTOM"
                elif ang > 155 and stage == "BOTTOM":
                    stage = "TOP"
                    rep_count += 1

                frame = _draw_overlay(frame, metrics, rep_count=rep_count)

            if writer.isOpened():
                writer.write(frame)

            if sampled_idx % 5 == 0:
                if est_sampled > 0:
                    pct = min(90, 15 + int((sampled_idx / est_sampled) * 75))
                    report(pct, f"Tracking pose & counting reps ({sampled_idx}/{est_sampled} frames)...")
                else:
                    pct = min(90, 15 + (sampled_idx % 75))
                    report(pct, f"Tracking pose & counting reps ({sampled_idx} frames processed)...")

    report(95, "Finalizing annotated video file...")
    cap.release()
    if writer.isOpened():
        writer.release()

    if not angles_seen:
        if os.path.exists(out_abs):
            os.remove(out_abs)
        report(100, "Completed")
        return None, "No lifter pose detected across frames. Try a clearer side-angle clip.", None

    min_ang = round(min(angles_seen), 1)
    max_ang = round(max(angles_seen), 1)
    in_range_pct = round((in_range_frames / len(angles_seen)) * 100.0, 1)

    report(100, "Completed")
    feedback = _generate_coaching_summary(exercise_name, min_ang, max_ang, rep_count)
    telemetry = {
        "media_type": "video",
        "exercise": exercise_name,
        "dominant_side": dominant_side,
        "reps": rep_count,
        "min_primary_angle": min_ang,
        "max_primary_angle": max_ang,
        "in_range_pct": in_range_pct,
        "frames_analyzed": len(angles_seen),
        "coaching_summary": feedback,
    }
    return f"uploads/{out_name}", feedback, telemetry