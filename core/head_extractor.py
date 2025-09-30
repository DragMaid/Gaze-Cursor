import cv2
import numpy as np
import mediapipe as mp
from math import sqrt, pow
from core.ui.utils import convert_to_coordinates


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

    @staticmethod
    def _calculate_points(mp_image, lm_res):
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

        LI = [convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in LII]
        RI = [convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in RII]
        G = convert_to_coordinates((lm_res[GI].x, lm_res[GI].y), img.shape)

        LIC = ((LI[0][0] + LI[1][0]) / 2, (LI[0][1] + LI[1][1]) / 2)
        RIC = ((RI[0][0] + RI[1][0]) / 2, (RI[0][1] + RI[1][1]) / 2)
        M = ((LIC[0] + RIC[0]) / 2, (LIC[1] + RIC[1]) / 2)

        LID = sqrt(pow(LI[0][0] - LI[1][0], 2) + pow(LI[0][1] - LI[1][1], 2))
        RID = sqrt(pow(RI[0][0] - RI[1][0], 2) + pow(RI[0][1] - RI[1][1], 2))

        AD = (LID + RID) / 2

        return {
            "LIC": LIC,
            "RIC": RIC,
            "G": G,
            "M": M,
            "AD": AD,
        }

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
        for point in self.head_points.values():
            if not isinstance(point, tuple):
                continue
            point = tuple(int(c) for c in point)
            cv2.circle(
                frame_np, point, 2, (0, 255, 0), -1)
        cv2.imshow(self.name, cv2.cvtColor(
            frame_np, cv2.COLOR_RGB2BGR))
