import cv2
import numpy as np
import mediapipe as mp
from core.ui.utils import (
    convert_to_coordinates,
    calculate_euclidian_distance,
    calculate_mid_point)


class HeadExtractor:
    """Handles frame capture and landmark-to-point calculations."""

    def __init__(self, name="Head view", view=False, capture_index=0):
        self.view = view
        self.name = name
        self.capture_index = capture_index
        self.cap = None
        self.frame_w = None
        self.frame_h = None
        self.head_points = {}

    def __enter__(self):
        self._setup()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cap is not None:
            self.cap.release()
        if self.view:
            cv2.destroyWindow(self.name)

    def _setup(self):
        if self.view:
            cv2.namedWindow(self.name)
        self.cap = cv2.VideoCapture(self.capture_index)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _calculate_points(self, mp_image, lm_res):
        """
        Convert LandmarkerResult into structured points.
        Uses original iris and glabella calculation logic.
        """
        img = mp_image.numpy_view()

        LII = [474, 476]  # Left Iris Index
        RII = [469, 471]  # Right Iris Index
        GI = 9            # Glabella index

        if not lm_res.face_landmarks:
            return

        lm_res = lm_res.face_landmarks[0]

        LI = np.array(list(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in LII))
        RI = np.array(list(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in RII))

        # Glabella point
        G = convert_to_coordinates((lm_res[GI].x, lm_res[GI].y), img.shape)

        # Left / Right eye iris center point
        LIC = calculate_mid_point(*LI)
        RIC = calculate_mid_point(*RI)

        # Both iris midpoint
        M = calculate_mid_point(LIC, RIC)

        # Left / Right eye diameters
        LID = calculate_euclidian_distance(*LI)
        RID = calculate_euclidian_distance(*RI)

        # Average iris diameter
        AD = (LID + RID) / 2

        # Left eye vertical point (2 parts)
        LEVS1 = [160, 144]
        LEVS1 = tuple(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in LEVS1)

        LEVS2 = [158, 153]
        LEVS2 = tuple(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in LEVS2)

        # Right eye vertical point (2 parts)
        REVS1 = [387, 373]
        REVS1 = tuple(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in REVS1)

        REVS2 = [385, 380]
        REVS2 = tuple(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in REVS2)

        # Left eye horizontal point (2 points)
        LEHS = [33, 133]
        LEHS = tuple(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in LEHS)

        # Right eye horizontal point (2 points)
        REHS = [362, 263]
        REHS = tuple(convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in REHS)

        points = {
            "LIC": tuple(LIC),
            "RIC": tuple(RIC),
            "G": tuple(G),
            "M": tuple(M),
            "AD": AD,
            "LEVS1": LEVS1,
            "LEVS2": LEVS2,
            "REVS1": REVS1,
            "REVS2": REVS2,
            "LEHS": LEHS,
            "REHS": REHS,
        }

        return points

    def get_frame_size(self):
        return self.frame_w, self.frame_h

    def get_points(self, frame, lm_res):
        self.head_points = self._calculate_points(frame, lm_res)
        return self.head_points

    def read(self):
        """Capture a frame from webcam and wrap it as a mediapipe Image."""
        success, frame = self.cap.read()
        if not success:
            raise RuntimeError("Can't receive frame (stream end?).")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    def show(self, frame):
        """Overlay points on frame if view mode is enabled."""
        if not self.view:
            raise RuntimeError("View was not enabled")

        if not self.head_points:
            return

        frame_np = np.copy(frame.numpy_view())
        for points in self.head_points.values():
            if isinstance(points, tuple):
                if points and isinstance(points[0], tuple):
                    for point in points:
                        point = tuple(int(c) for c in point)
                        cv2.circle(
                            frame_np, point, 2, (0, 255, 0), -1)
                else:
                    point = tuple(int(c) for c in points)
                    cv2.circle(
                        frame_np, point, 2, (0, 255, 0), -1)

        cv2.imshow(self.name, cv2.cvtColor(
            frame_np, cv2.COLOR_RGB2BGR))
