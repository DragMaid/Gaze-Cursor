import cv2
import numpy as np
from core.ui.utils import convert_to_coordinates
from collections import defaultdict
import time


class Calibrator:
    CALIBRATION_POINTS = {
        "MP": (0.5, 0.5),  # center
        "TL": (0.1, 0.1),  # top-left
        "TR": (0.9, 0.1),  # top-right
        "BL": (0.1, 0.9),  # bottom-left
        "BR": (0.9, 0.9)   # bottom-right
    }

    def __init__(self, size=(1920, 1080)):
        self.screen_width, self.screen_height = size
        self._calibration_points_px = self._calculate_calibration_px()
        self.current_calibration_index = 0
        self._calibration_results = {
            segment: defaultdict(list) for segment
            in self.CALIBRATION_POINTS.keys()}
        self._calibration_extracted = None
        self._setup_ui()

    def get_screen_size(self):
        return self.screen_width, self.screen_height

    def _calculate_calibration_px(self):
        _calibration_points_px = {}
        for key, (x, y) in self.CALIBRATION_POINTS.items():
            n_x, n_y = convert_to_coordinates(
                (x, y), (self.screen_height, self.screen_width))
            _calibration_points_px[key] = (int(n_x), int(n_y))
        return _calibration_points_px

    def next_point(self):
        keys = self._calibration_results.keys()
        if self.current_calibration_index + 1 < len(keys):
            self.current_calibration_index += 1
            return True
        return False

    def get_current_key(self):
        keys = self._calibration_results.keys()
        return list(keys)[self.current_calibration_index]

    def add_calibration(self, point):
        key = self.get_current_key()
        for pk, pv in point.items():
            self._calibration_results[key][pk].append(pv)


class CalibratorUI(Calibrator):
    def __init__(self, radius=30, calibrate_time=3, **kwargs):
        super().__init__(**kwargs)
        self.radius = radius
        self.calibrate_time = calibrate_time
        self.clicked_point = None
        self.start_time = None
        self.point_is_pressed = False
        self.is_calibrating = True

    def run(self, calibrate_point):
        if not self.is_calibrating:
            return

        frame = np.ones((self.screen_height, self.screen_width, 3),
                        dtype=np.uint8) * 255

        point = self._calibration_points_px[self.get_current_key()]

        # Visualize calibration points
        color = (0, 0, 255) if self.point_is_pressed else (0, 255, 0)
        cv2.circle(frame, point, self.radius, color, -1)
        cv2.imshow("Calibration", frame)

        # Handle mouse click detection
        if self.clicked_point is not None:
            distance = np.hypot(
                self.clicked_point[0] - point[0],
                self.clicked_point[1] - point[1])
            if distance < self.radius:
                self.point_is_pressed = True
                if self.start_time is None:  # start timer once pressed
                    self.start_time = time.time()
            self.clicked_point = None

        # If pressed, check timer
        if self.point_is_pressed and self.start_time is not None:
            if calibrate_point:
                self.add_calibration(calibrate_point)
            elapsed = time.time() - self.start_time
            if elapsed >= self.calibrate_time:
                self.next_point()

    def next_point(self):
        if super().next_point():
            self.point_is_pressed = False
            self.clicked_point = None
            self.start_time = None
        else:
            self._calibration_extracted = self._extract_points()
            self.is_calibrating = False
            cv2.destroyWindow("Calibration")
            # Removes all the calibration points on screen
            # frame = np.ones((self.screen_height, self.screen_width, 3),
            # dtype=np.uint8) * 255
            # cv2.imshow("Calibration", frame)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def _setup_ui(self):
        cv2.namedWindow("Calibration", cv2.WND_PROP_FULLSCREEN)
        cv2.setMouseCallback("Calibration", self._mouse_callback)

    # FIX: wrong format
    def _extract_points(self):
        # Will only get from MP segment
        result = self._calibration_results["MP"]
        Gm = [sum(pos) / len(result["G"]) for pos in zip(*result["G"])]
        Mm = [sum(pos) / len(result["M"]) for pos in zip(*result["M"])]
        Am = sum(result["AD"]) / len(result["AD"])
        return {
            "Gm": Gm,
            "Mm": Mm,
            "Am": Am,
        }

    def get_regression_data(self):
        X = [sub[0] for seg in self._calibration_results.values()
             for sub in seg["M"]]

        XA = [
            self._calibration_points_px[key][0]
            for key in self._calibration_points_px.keys()
            for _ in self._calibration_results[key]["M"]
        ]

        Y = [sub[1] for seg in self._calibration_results.values()
             for sub in seg["M"]]

        YA = [
            self._calibration_points_px[key][1]
            for key in self._calibration_points_px.keys()
            for _ in self._calibration_results[key]["M"]
        ]

        return (X, XA), (Y, YA)

    def get_extract_points(self):
        return self._calibration_extracted

    def get_calibration_results(self):
        return self._calibration_results
