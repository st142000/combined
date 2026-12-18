"""
MediaPipe Tasks Video Motion-Capture & Stateless Rig Retargeting (`MocapClip`).

Extracts smoothed facial blendshapes, head pose, upper-body arm FK angles
(strictly locking hips/knees/feet below waist), and hand poses offline from
any reference video using ``mediapipe.tasks.python.vision`` and ``scipy``,
then exports compact JSON clips for zero-overhead multi-worker replay.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.signal import savgol_filter

__all__ = [
    "DEFAULT_MEDIAPIPE_MODELS_DIR",
    "MocapClip",
    "MocapSample",
    "extract_mocap_from_video",
    "record_mocap_from_webcam",
]

_ENGINE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MEDIAPIPE_MODELS_DIR = _ENGINE_ROOT / "assets" / "models" / "mediapipe"


@dataclass(frozen=True)
class MocapSample:
    """Stateless per-frame upper-body & facial motion sample."""

    head_yaw: float = 0.0
    head_roll: float = 0.0
    head_pitch: float = 0.0
    brow_lift_L: float = 0.0
    brow_lift_R: float = 0.0
    brow_rot_L: float = 0.0
    brow_rot_R: float = 0.0
    blink_L: float = 0.0
    blink_R: float = 0.0
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    mouth_open: float = 0.0
    mouth_width: float = 1.0
    mouth_smile: float = 0.24
    mouth_pucker: float = 0.0
    shoulder_L: float = 105.0
    elbow_L: float = 98.0
    shoulder_R: float = 75.0
    elbow_R: float = 82.0
    hand_L: str = "relaxed"
    hand_R: str = "relaxed"


_FLOAT_CHANNELS = (
    "head_yaw", "head_roll", "head_pitch",
    "brow_lift_L", "brow_lift_R", "brow_rot_L", "brow_rot_R",
    "blink_L", "blink_R", "gaze_x", "gaze_y",
    "mouth_open", "mouth_width", "mouth_smile", "mouth_pucker",
    "shoulder_L", "elbow_L", "shoulder_R", "elbow_R",
)
_ANGLE_CHANNELS = frozenset(("shoulder_L", "elbow_L", "shoulder_R", "elbow_R"))


def _debounce_hand_labels(labels: Sequence[str], win: int = 5) -> List[str]:
    """Suppresses brief 1-2 frame classifier flicker in hand pose sequences using majority voting."""
    n = len(labels)
    if n <= 2:
        return list(labels)
    w = max(3, int(win) | 1)
    half = w // 2
    out: List[str] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        counts: Dict[str, int] = {}
        for lbl in labels[lo:hi]:
            counts[lbl] = counts.get(lbl, 0) + 1
        max_cnt = max(counts.values())
        winners = [k for k, v in counts.items() if v == max_cnt]
        if len(winners) == 1:
            out.append(winners[0])
        elif out and out[-1] in winners:
            out.append(out[-1])
        else:
            out.append(labels[i])
    return out


def _interp_missing(arr: np.ndarray, valid: np.ndarray, default_val: float) -> np.ndarray:
    """Fills missing frames linearly between valid detections."""
    n = len(arr)
    if n == 0:
        return arr
    idx = np.arange(n)
    good = idx[valid]
    if len(good) == 0:
        return np.full(n, default_val, dtype=np.float32)
    if len(good) == 1:
        return np.full(n, float(arr[good[0]]), dtype=np.float32)
    return np.interp(idx, good, arr[good]).astype(np.float32)


def _smooth_savgol(arr: np.ndarray, win_frames: int, polyorder: int = 2) -> np.ndarray:
    """Applies zero-phase Savitzky-Golay smoothing safely across short or long arrays."""
    n = len(arr)
    if n < 5 or win_frames < 3:
        return arr.astype(np.float32)
    w = min(n if n % 2 == 1 else n - 1, win_frames if win_frames % 2 == 1 else win_frames + 1)
    if w <= polyorder or w < 3:
        return arr.astype(np.float32)
    return savgol_filter(arr.astype(np.float64), window_length=w, polyorder=polyorder).astype(np.float32)


class MocapClip:
    """Cacheable, multi-worker-safe container for smoothed MediaPipe motion curves."""

    def __init__(
        self,
        fps: float,
        duration: float,
        channels: Dict[str, np.ndarray],
        hand_L: List[str],
        hand_R: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.fps = max(1.0, float(fps))
        self.duration = max(0.0, float(duration))
        self.channels = {k: np.asarray(v, dtype=np.float32) for k, v in channels.items()}
        self._n_frames = max(1, len(next(iter(self.channels.values()))) if self.channels else 1)
        self.hand_L = list(hand_L) if hand_L else ["relaxed"] * self._n_frames
        self.hand_R = list(hand_R) if hand_R else ["relaxed"] * self._n_frames
        self.metadata = dict(metadata or {})

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MocapClip":
        """Constructs a MocapClip from parsed JSON dictionary."""
        fps = float(data.get("fps", 30.0))
        duration = float(data.get("duration", 0.0))
        ch = {k: np.asarray(data["channels"][k], dtype=np.float32) for k in _FLOAT_CHANNELS if k in data.get("channels", {})}
        return cls(
            fps=fps,
            duration=duration,
            channels=ch,
            hand_L=list(data.get("hand_L", [])),
            hand_R=list(data.get("hand_R", [])),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def load(cls, path: str) -> "MocapClip":
        """Loads a cached motion clip JSON file."""
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_dict(self) -> Dict[str, Any]:
        """Serializes clip curves into JSON-safe primitives."""
        return {
            "version": 1,
            "fps": round(self.fps, 4),
            "duration": round(self.duration, 4),
            "n_frames": self._n_frames,
            "metadata": self.metadata,
            "channels": {k: [round(float(x), 4) for x in v.tolist()] for k, v in self.channels.items()},
            "hand_L": self.hand_L,
            "hand_R": self.hand_R,
        }

    def save(self, path: str) -> Path:
        """Writes smoothed motion clip to JSON for fast multi-worker replay."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    def smooth(self, window_s: float = 0.22, polyorder: int = 2) -> "MocapClip":
        """Returns a new MocapClip with Savitzky-Golay channels, unwrapped angles, and debounced hands."""
        win_frames = max(3, int(round(window_s * self.fps)))
        fast_win = max(3, int(round(min(0.10, window_s) * self.fps)))
        hand_win = min(7, max(5, int(round(0.18 * self.fps)) | 1))
        out_ch: Dict[str, np.ndarray] = {}
        for k, arr in self.channels.items():
            if k in ("blink_L", "blink_R", "mouth_open", "mouth_width", "mouth_pucker"):
                out_ch[k] = _smooth_savgol(arr, fast_win, polyorder=min(2, polyorder))
            elif k in _ANGLE_CHANNELS:
                unwrapped = np.rad2deg(np.unwrap(np.deg2rad(arr.astype(np.float64)))).astype(np.float32)
                out_ch[k] = _smooth_savgol(unwrapped, win_frames, polyorder=polyorder)
            else:
                out_ch[k] = _smooth_savgol(arr, win_frames, polyorder=polyorder)
        hand_l_sm = _debounce_hand_labels(self.hand_L, win=hand_win)
        hand_r_sm = _debounce_hand_labels(self.hand_R, win=hand_win)
        return MocapClip(self.fps, self.duration, out_ch, hand_l_sm, hand_r_sm, self.metadata)

    def sample(self, time_sec: float) -> MocapSample:
        """Statelessly samples linearly interpolated upper-body & facial motion at ``time_sec``."""
        t = max(0.0, min(self.duration, float(time_sec)))
        f_idx = min(float(self._n_frames - 1), t * self.fps)
        i0 = int(math.floor(f_idx))
        i1 = min(self._n_frames - 1, i0 + 1)
        frac = f_idx - i0

        def _val(name: str, default: float) -> float:
            arr = self.channels.get(name)
            if arr is None or len(arr) == 0:
                return default
            idx0 = min(i0, len(arr) - 1)
            idx1 = min(i1, len(arr) - 1)
            v0 = float(arr[idx0])
            v1 = float(arr[idx1])
            if name in _ANGLE_CHANNELS:
                delta = ((v1 - v0 + 180.0) % 360.0) - 180.0
                return v0 + delta * frac
            return float(v0 * (1.0 - frac) + v1 * frac)

        hl = self.hand_L[min(i0, len(self.hand_L) - 1)] if self.hand_L else "relaxed"
        hr = self.hand_R[min(i0, len(self.hand_R) - 1)] if self.hand_R else "relaxed"
        return MocapSample(
            head_yaw=_val("head_yaw", 0.0),
            head_roll=_val("head_roll", 0.0),
            head_pitch=_val("head_pitch", 0.0),
            brow_lift_L=_val("brow_lift_L", 0.0),
            brow_lift_R=_val("brow_lift_R", 0.0),
            brow_rot_L=_val("brow_rot_L", 0.0),
            brow_rot_R=_val("brow_rot_R", 0.0),
            blink_L=max(0.0, min(1.0, _val("blink_L", 0.0))),
            blink_R=max(0.0, min(1.0, _val("blink_R", 0.0))),
            gaze_x=_val("gaze_x", 0.0),
            gaze_y=_val("gaze_y", 0.0),
            mouth_open=max(0.0, min(1.0, _val("mouth_open", 0.0))),
            mouth_width=max(0.65, min(1.35, _val("mouth_width", 1.0))),
            mouth_smile=max(-0.25, min(0.65, _val("mouth_smile", 0.24))),
            mouth_pucker=max(0.0, min(1.0, _val("mouth_pucker", 0.0))),
            shoulder_L=_val("shoulder_L", 105.0),
            elbow_L=_val("elbow_L", 98.0),
            shoulder_R=_val("shoulder_R", 75.0),
            elbow_R=_val("elbow_R", 82.0),
            hand_L=hl,
            hand_R=hr,
        )


def _classify_hand_landmarks(lm: Any) -> str:
    """Classifies 21 MediaPipe hand landmarks into supported HandPose names."""
    def _dist(idx_a: int, idx_b: int) -> float:
        return math.hypot(lm[idx_a].x - lm[idx_b].x, lm[idx_a].y - lm[idx_b].y)

    palm_scale = max(1e-4, _dist(0, 9))
    idx_ext = _dist(0, 8) / palm_scale > 1.55 and _dist(0, 8) > _dist(0, 6) * 1.12
    mid_ext = _dist(0, 12) / palm_scale > 1.50 and _dist(0, 12) > _dist(0, 10) * 1.12
    ring_ext = _dist(0, 16) / palm_scale > 1.40 and _dist(0, 16) > _dist(0, 14) * 1.10
    pinky_ext = _dist(0, 20) / palm_scale > 1.28 and _dist(0, 20) > _dist(0, 18) * 1.08

    if _dist(4, 8) / palm_scale < 0.34 and _dist(0, 8) / palm_scale > 1.05:
        return "pinch"
    if idx_ext and mid_ext and (not ring_ext) and (not pinky_ext):
        return "peace"
    if idx_ext and (not mid_ext) and (not ring_ext):
        return "point"
    if (int(idx_ext) + int(mid_ext) + int(ring_ext) + int(pinky_ext)) >= 3:
        return "open"

    tip_mcp_avg = sum(_dist(m, t) for m, t in ((5, 8), (9, 12), (13, 16), (17, 20))) / (4.0 * palm_scale)
    thumb_ext = _dist(2, 4) / palm_scale > 0.55 and _dist(0, 4) > _dist(0, 3) * 1.06
    if (
        thumb_ext
        and tip_mcp_avg < 0.65
        and ((lm[2].y - lm[4].y) / palm_scale > 0.38)
        and ((lm[3].y - lm[4].y) / palm_scale > 0.12)
    ):
        return "thumbs_up"

    if tip_mcp_avg < 0.44:
        return "fist"
    if tip_mcp_avg < 0.62:
        return "grip"
    return "relaxed"


def _clamp_angle_deg(val: float, lo: float, hi: float) -> float:
    """Wraps angle into [-180, 180] around range midpoint then clamps smoothly."""
    mid = 0.5 * (lo + hi)
    diff = ((val - mid + 180.0) % 360.0) - 180.0
    return max(lo, min(hi, mid + diff))


def _process_capture(
    cap: Any,
    fps: float,
    models_dir: Optional[str] = None,
    smooth_s: float = 0.22,
    mirror: bool = True,
    max_duration_s: Optional[float] = None,
    show_preview: bool = False,
) -> MocapClip:
    """Shared MediaPipe Face/Pose/Hand extraction loop over an opened cv2.VideoCapture."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python.core import base_options
    from mediapipe.tasks.python import vision
    import time

    m_dir = Path(models_dir) if models_dir else DEFAULT_MEDIAPIPE_MODELS_DIR
    face_model = m_dir / "face_landmarker.task"
    pose_model = m_dir / "pose_landmarker_lite.task"
    hand_model = m_dir / "hand_landmarker.task"
    for mp_file in (face_model, pose_model, hand_model):
        if not mp_file.is_file():
            raise FileNotFoundError(f"Required MediaPipe task model missing: {mp_file}")

    buffers: Dict[str, List[float]] = {k: [] for k in _FLOAT_CHANNELS}
    face_valid: List[bool] = []
    pose_valid: List[bool] = []
    hand_l_seq: List[str] = []
    hand_r_seq: List[str] = []

    face_opts = vision.FaceLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(face_model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(pose_model)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(hand_model)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )

    try:
        with (
            vision.FaceLandmarker.create_from_options(face_opts) as face_det,
            vision.PoseLandmarker.create_from_options(pose_opts) as pose_det,
            vision.HandLandmarker.create_from_options(hand_opts) as hand_det,
        ):
            t0 = time.perf_counter()
            while True:
                if max_duration_s is not None and (time.perf_counter() - t0) >= float(max_duration_s):
                    break
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                f_res = face_det.detect(mp_img)
                p_res = pose_det.detect(mp_img)
                h_res = hand_det.detect(mp_img)

                if f_res.face_blendshapes:
                    face_valid.append(True)
                    bs = {b.category_name: float(b.score) for b in f_res.face_blendshapes[0]}
                    yaw_rad, pitch_deg, roll_deg = 0.0, 0.0, 0.0
                    if f_res.facial_transformation_matrixes:
                        mat = np.asarray(f_res.facial_transformation_matrixes[0], dtype=np.float64)
                        sy = math.hypot(mat[0, 0], mat[1, 0])
                        yaw_rad = math.atan2(-mat[2, 0], sy)
                        pitch_deg = math.degrees(math.atan2(mat[2, 1], mat[2, 2]))
                        roll_deg = math.degrees(math.atan2(mat[1, 0], mat[0, 0]))
                    sign_m = -1.0 if mirror else 1.0
                    buffers["head_yaw"].append(max(-1.0, min(1.0, (yaw_rad / 0.55) * sign_m)))
                    buffers["head_roll"].append(max(-18.0, min(18.0, roll_deg * sign_m)))
                    buffers["head_pitch"].append(max(-14.0, min(14.0, pitch_deg * 0.45)))

                    b_in = bs.get("browInnerUp", 0.0)
                    b_out_l = bs.get("browOuterUpRight" if mirror else "browOuterUpLeft", 0.0)
                    b_out_r = bs.get("browOuterUpLeft" if mirror else "browOuterUpRight", 0.0)
                    b_dn_l = bs.get("browDownRight" if mirror else "browDownLeft", 0.0)
                    b_dn_r = bs.get("browDownLeft" if mirror else "browDownRight", 0.0)
                    buffers["brow_lift_L"].append(0.012 * (0.65 * b_in + 0.55 * b_out_l - 0.5 * b_dn_l))
                    buffers["brow_lift_R"].append(0.012 * (0.65 * b_in + 0.55 * b_out_r - 0.5 * b_dn_r))
                    buffers["brow_rot_L"].append(-6.0 * (b_out_l - b_in) + 8.0 * b_dn_l)
                    buffers["brow_rot_R"].append(6.0 * (b_out_r - b_in) - 8.0 * b_dn_r)
                    buffers["blink_L"].append(min(1.0, bs.get("eyeBlinkRight" if mirror else "eyeBlinkLeft", 0.0) * 1.15))
                    buffers["blink_R"].append(min(1.0, bs.get("eyeBlinkLeft" if mirror else "eyeBlinkRight", 0.0) * 1.15))

                    look_x = (bs.get("eyeLookOutRight", 0.0) - bs.get("eyeLookOutLeft", 0.0)) * 0.018 * sign_m
                    look_y = (bs.get("eyeLookDownLeft", 0.0) - bs.get("eyeLookUpLeft", 0.0)) * 0.015
                    buffers["gaze_x"].append(look_x)
                    buffers["gaze_y"].append(look_y)

                    jaw = bs.get("jawOpen", 0.0)
                    pucker = bs.get("mouthPucker", 0.0)
                    funnel = bs.get("mouthFunnel", 0.0)
                    smile_avg = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
                    buffers["mouth_open"].append(min(1.0, jaw * 1.35))
                    buffers["mouth_width"].append(max(0.68, min(1.32, 1.0 + 0.25 * smile_avg - 0.34 * pucker - 0.16 * funnel)))
                    buffers["mouth_smile"].append(max(-0.20, min(0.62, 0.16 + 0.52 * smile_avg)))
                    buffers["mouth_pucker"].append(min(1.0, pucker + 0.5 * funnel))
                else:
                    face_valid.append(False)
                    for k, dv in (
                        ("head_yaw", 0.0), ("head_roll", 0.0), ("head_pitch", 0.0),
                        ("brow_lift_L", 0.0), ("brow_lift_R", 0.0), ("brow_rot_L", 0.0), ("brow_rot_R", 0.0),
                        ("blink_L", 0.0), ("blink_R", 0.0), ("gaze_x", 0.0), ("gaze_y", 0.0),
                        ("mouth_open", 0.0), ("mouth_width", 1.0), ("mouth_smile", 0.24), ("mouth_pucker", 0.0),
                    ):
                        buffers[k].append(dv)

                # Strictly upper-body pose landmarks 11..16 (shoulders, elbows, wrists; NEVER touch waist/legs)
                if p_res.pose_landmarks:
                    pose_valid.append(True)
                    lm = p_res.pose_landmarks[0]
                    if mirror:
                        l_pair = ((12, 14, 16), 1.0)
                        r_pair = ((11, 13, 15), 1.0)
                    else:
                        l_pair = ((11, 13, 15), -1.0)
                        r_pair = ((12, 14, 16), -1.0)
                    (ls, le, lw), sx_l = l_pair
                    (rs, re_, rw), sx_r = r_pair
                    sh_l = _clamp_angle_deg(math.degrees(math.atan2(lm[le].y - lm[ls].y, (lm[le].x - lm[ls].x) * sx_l)), 72.0, 148.0)
                    el_l = _clamp_angle_deg(math.degrees(math.atan2(lm[lw].y - lm[le].y, (lm[lw].x - lm[le].x) * sx_l)), -35.0, 135.0)
                    sh_r = _clamp_angle_deg(math.degrees(math.atan2(lm[re_].y - lm[rs].y, (lm[re_].x - lm[rs].x) * sx_r)), 32.0, 108.0)
                    el_r = _clamp_angle_deg(math.degrees(math.atan2(lm[rw].y - lm[re_].y, (lm[rw].x - lm[re_].x) * sx_r)), 45.0, 215.0)
                    buffers["shoulder_L"].append(sh_l)
                    buffers["elbow_L"].append(el_l)
                    buffers["shoulder_R"].append(sh_r)
                    buffers["elbow_R"].append(el_r)
                else:
                    pose_valid.append(False)
                    buffers["shoulder_L"].append(105.0)
                    buffers["elbow_L"].append(98.0)
                    buffers["shoulder_R"].append(75.0)
                    buffers["elbow_R"].append(82.0)

                hl, hr = "relaxed", "relaxed"
                if h_res.hand_landmarks and h_res.handedness:
                    for h_lm, h_meta in zip(h_res.hand_landmarks, h_res.handedness):
                        side_label = (h_meta[0].category_name or "").lower()
                        cls_name = _classify_hand_landmarks(h_lm)
                        is_char_left = (side_label == "right") if mirror else (side_label == "left")
                        if is_char_left:
                            hl = cls_name
                        else:
                            hr = cls_name
                hand_l_seq.append(hl)
                hand_r_seq.append(hr)

                if show_preview:
                    disp = cv2.flip(bgr, 1) if mirror else bgr.copy()
                    cv2.putText(disp, "Recording Mocap (Press Q to finish)", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 180), 2)
                    cv2.imshow("Antigravity MediaPipe Mocap", disp)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
            elapsed_s = max(1e-3, time.perf_counter() - t0)
    finally:
        if show_preview:
            cv2.destroyAllWindows()

    n_frames = len(face_valid)
    fv = np.asarray(face_valid, dtype=bool)
    pv = np.asarray(pose_valid, dtype=bool)
    face_defaults = {
        "head_yaw": 0.0, "head_roll": 0.0, "head_pitch": 0.0,
        "brow_lift_L": 0.0, "brow_lift_R": 0.0, "brow_rot_L": 0.0, "brow_rot_R": 0.0,
        "blink_L": 0.0, "blink_R": 0.0, "gaze_x": 0.0, "gaze_y": 0.0,
        "mouth_open": 0.0, "mouth_width": 1.0, "mouth_smile": 0.24, "mouth_pucker": 0.0,
    }
    pose_defaults = {"shoulder_L": 105.0, "elbow_L": 98.0, "shoulder_R": 75.0, "elbow_R": 82.0}

    interp_ch: Dict[str, np.ndarray] = {}
    for k, dv in face_defaults.items():
        interp_ch[k] = _interp_missing(np.asarray(buffers[k], dtype=np.float32), fv, dv)
    for k, dv in pose_defaults.items():
        interp_ch[k] = _interp_missing(np.asarray(buffers[k], dtype=np.float32), pv, dv)

    eff_fps = (float(n_frames) / elapsed_s) if (max_duration_s is not None and n_frames > 0) else float(fps)
    duration = float(n_frames) / eff_fps if n_frames > 0 else 0.0
    return MocapClip(
        fps=eff_fps,
        duration=duration,
        channels=interp_ch,
        hand_L=hand_l_seq,
        hand_R=hand_r_seq,
        metadata={"lower_body_locked": True, "n_frames": n_frames},
    ).smooth(window_s=smooth_s)


def extract_mocap_from_video(
    video_path: str,
    output_json: Optional[str] = None,
    models_dir: Optional[str] = None,
    smooth_s: float = 0.22,
    mirror: bool = True,
) -> MocapClip:
    """Runs MediaPipe Face/Pose/Hand Landmarkers across ``video_path`` to build a smoothed ``MocapClip``."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0:
        fps = 30.0
    try:
        clip = _process_capture(cap, fps=fps, models_dir=models_dir, smooth_s=smooth_s, mirror=mirror)
    finally:
        cap.release()
    clip.metadata["source"] = str(video_path)
    if output_json:
        clip.save(output_json)
    return clip


def record_mocap_from_webcam(
    output_json: str,
    duration_s: float = 15.0,
    camera_idx: int = 0,
    models_dir: Optional[str] = None,
    smooth_s: float = 0.22,
    mirror: bool = True,
    show_preview: bool = True,
) -> MocapClip:
    """Captures live webcam acting via MediaPipe Landmarkers and exports smoothed ``MocapClip`` JSON."""
    import cv2

    cap = cv2.VideoCapture(int(camera_idx))
    if not cap.isOpened():
        raise IOError(f"Could not open webcam index {camera_idx}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0
    try:
        clip = _process_capture(
            cap, fps=fps, models_dir=models_dir, smooth_s=smooth_s,
            mirror=mirror, max_duration_s=duration_s, show_preview=show_preview,
        )
    finally:
        cap.release()
    clip.metadata["source"] = f"webcam:{camera_idx}"
    clip.save(output_json)
    return clip


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MediaPipe Upper-Body & Facial Motion-Capture Extractor")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=str, help="Input reference video (.mp4/.mov) to retarget")
    src.add_argument("--webcam", type=float, metavar="SECONDS", help="Capture live webcam clip for N seconds")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output mocap JSON path")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--smooth", type=float, default=0.22, help="Savitzky-Golay smoothing window in seconds")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror mapping")
    parser.add_argument("--headless", action="store_true", help="Disable webcam OpenCV preview window")
    args = parser.parse_args()

    if args.video:
        out_clip = extract_mocap_from_video(
            args.video, output_json=args.output, smooth_s=args.smooth, mirror=not args.no_mirror,
        )
    else:
        out_clip = record_mocap_from_webcam(
            args.output, duration_s=args.webcam, camera_idx=args.camera,
            smooth_s=args.smooth, mirror=not args.no_mirror, show_preview=not args.headless,
        )
    print(f"[Mocap] Saved {out_clip._n_frames} frames ({out_clip.duration:.2f}s @ {out_clip.fps:.1f}fps) -> {args.output}")
