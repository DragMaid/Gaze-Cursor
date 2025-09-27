import cv2
import numpy as np
from core.ui.utils import convert_to_coordinates


class Calibrator:
    CALIBRATION_POINTS = [
        (0.5, 0.5),  # center
        (0.1, 0.1),  # top-left
        (0.9, 0.1),  # top-right
        (0.1, 0.9),  # bottom-left
        (0.9, 0.9)   # bottom-right
    ]

    def __init__(self, size=(1920, 1080)):
        self.screen_width, self.screen_height = size
        self.calibration_points_px = self._calculate_calibration_px()
        self.current_calibration_index = 0
        self.calibration_results = [[] for _ in self.calibration_points_px]
        self._setup_ui()

    def _calculate_calibration_px(self):
        calibration_points_px = []
        for x, y in self.CALIBRATION_POINTS:
            n_x, n_y = convert_to_coordinates(
                (x, y), (self.screen_height, self.screen_width))
            calibration_points_px.append((int(n_x), int(n_y)))
        return calibration_points_px

    def next_point(self):
        if self.current_calibration_index + 1 < len(self.calibration_results):
            self.current_calibration_index += 1
            return True
        return False

    def add_calibration(self, point):
        self.calibration_results[self.calibration_results].append(point)


class CalibratorUI(Calibrator):
    def __init__(self, radius=30, **kwargs):
        super().__init__(**kwargs)
        self.radius = radius
        self.clicked_point = None

    def run(self):
        frame = np.ones((self.screen_height, self.screen_width, 3),
                        dtype=np.uint8) * 255

        point = self.calibration_points_px[self.current_calibration_index]

        cv2.circle(frame, point, self.radius, (0, 0, 255), -1)
        cv2.imshow("Calibration", frame)

        if self.clicked_point is not None:
            dist = np.hypot(
                self.clicked_point[0] - point[0],
                self.clicked_point[1] - point[1])

        if dist < self.radius:
            self.clicked_point = None

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def _setup_ui(self):
        cv2.namedWindow("Calibration", cv2.WND_PROP_FULLSCREEN)
        cv2.setMouseCallback("Calibration", self._mouse_callback)
