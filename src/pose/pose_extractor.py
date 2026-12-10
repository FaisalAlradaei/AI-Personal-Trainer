"""MediaPipe Pose Landmarker (Tasks API) wrapper for webcam frames and video files.

Model file: pose_landmarker_full.task, downloaded once to models/ on first use from the
official MediaPipe model storage (see docs: developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).
"""
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
MODEL_PATH = Path("models/pose_landmarker_full.task")

# 2D drawing connections between MediaPipe landmark indices (body only)
CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
               (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32),
               (27, 31), (28, 32)]


def ensure_model(path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class PoseExtractor:
    def __init__(self, model_path=MODEL_PATH, min_conf=0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
        self.mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=min_conf, min_pose_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, frame_bgr, timestamp_ms):
        """Returns dict(world (33,3) metres, image (33,3) normalised, visibility (33,)) or None."""
        ts = int(max(timestamp_ms, self._last_ts + 1))  # VIDEO mode needs increasing timestamps
        self._last_ts = ts
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(img, ts)
        if not res.pose_world_landmarks:
            return None
        w = res.pose_world_landmarks[0]
        im = res.pose_landmarks[0]
        return dict(world=np.array([[p.x, p.y, p.z] for p in w]),
                    image=np.array([[p.x, p.y, p.z] for p in im]),
                    visibility=np.array([p.visibility for p in im]))

    def close(self):
        self.landmarker.close()


def is_frontal(image_lm, ratio=0.35):
    """Rough camera-view check: shoulder width vs torso height in the image.
    Front view -> wide shoulders; side view -> shoulders overlap."""
    sh = abs(image_lm[11, 0] - image_lm[12, 0])
    torso = abs((image_lm[11, 1] + image_lm[12, 1]) / 2 - (image_lm[23, 1] + image_lm[24, 1]) / 2) + 1e-6
    return bool(sh / torso > ratio)


def draw_skeleton(frame_bgr, image_lm, visibility, color=(0, 200, 120)):
    import cv2
    h, w = frame_bgr.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in image_lm]
    for a, b in CONNECTIONS:
        if visibility[a] > 0.5 and visibility[b] > 0.5:
            cv2.line(frame_bgr, pts[a], pts[b], color, 3, cv2.LINE_AA)
    for k in range(11, 33):
        if visibility[k] > 0.5:
            cv2.circle(frame_bgr, pts[k], 4, (255, 255, 255), -1, cv2.LINE_AA)
    return frame_bgr
