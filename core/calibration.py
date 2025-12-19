from core.ui.utils import convert_to_coordinates
from collections import defaultdict
from core.regression import train_regression_model
import time
import numpy as np
import cv2


class Calibrator:
    """Core calibration logic, independent of UI."""

    def __init__(self, size=(1920, 1080), calibration_points=None):
        self.screen_width, self.screen_height = size

        # Default 5-point pattern if not given
        self.CALIBRATION_POINTS = calibration_points or {
            "MP": (0.5, 0.5),  # center
            "TL": (0.1, 0.1),  # top-left
            "TR": (0.9, 0.1),  # top-right
            "BL": (0.1, 0.9),  # bottom-left
            "BR": (0.9, 0.9),  # bottom-right
        }

        self.calibration_order = list(self.CALIBRATION_POINTS.keys())
        self._calibration_points_px = self._calculate_calibration_px()
        self.current_index = 0

        # results per segment
        self._calibration_results = {
            seg: defaultdict(list) for seg in self.calibration_order
        }
        self._summary = None

    def _calculate_calibration_px(self):
        """Convert normalized coordinates to pixel coordinates."""
        points_px = {}
        for key, (x, y) in self.CALIBRATION_POINTS.items():
            px, py = convert_to_coordinates(
                (x, y), (self.screen_height, self.screen_width)
            )
            points_px[key] = (int(px), int(py))
        return points_px

    def get_current_key(self):
        return self.calibration_order[self.current_index]

    def get_current_point(self):
        return self._calibration_points_px[self.get_current_key()]

    def add_calibration(self, point_dict):
        """Add calibration data for the current segment."""
        key = self.get_current_key()
        for k, v in point_dict.items():
            self._calibration_results[key][k].append(v)

    def next_point(self):
        """Advance to next calibration point. Return False if done."""
        if self.current_index + 1 < len(self.calibration_order):
            self.current_index += 1
            return True
        else:
            self._summary = self._extract_points()
            return False

    def _extract_points(self):
        """Summarize results (currently only center point)."""
        result = self._calibration_results["MP"]

        if not result or not result["G"]:
            return {}

        Gm = np.mean(result["G"], axis=0).tolist()
        Mm = np.mean(result["M"], axis=0).tolist()
        Am = float(np.mean(result["AD"])) if result["AD"] else None

        return {"Gm": Gm, "Mm": Mm, "Am": Am}

    def get_summary(self):
        return self._summary

    def get_regression_data(self):
        """Return calibration pairs for regression."""
        M_points = np.array(
            [sub for seg in self._calibration_results.values()
             for sub in seg["M"]]
        )
        A_points = np.array(
            [
                self._calibration_points_px[key]
                for key, seg in self._calibration_results.items()
                for _ in seg["M"]
            ]
        )

        if M_points.size == 0 or A_points.size == 0:
            return None

        return (M_points[:, 0], A_points[:, 0]), \
               (M_points[:, 1], A_points[:, 1])

    def get_results(self):
        return self._calibration_results


class OpenCVCalibratorUI:
    """Handles visualization and mouse input for calibration."""

    def __init__(self, calibrator: Calibrator, radius=30, calibrate_time=3):
        self.calibrator = calibrator
        self.radius = radius
        self.calibrate_time = calibrate_time

        self.clicked_point = None
        self.point_is_pressed = False
        self.start_time = None
        self.is_calibrating = True

        self._setup_ui()

    def _setup_ui(self):
        cv2.namedWindow("Calibration", cv2.WND_PROP_FULLSCREEN)
        cv2.setMouseCallback("Calibration", self._mouse_callback)

    def _mouse_callback(self, event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def _handle_clicked_point(self, point):
        if self.clicked_point is not None:
            distance = np.hypot(
                self.clicked_point[0] - point[0],
                self.clicked_point[1] - point[1],
            )
            if distance < self.radius:
                self.point_is_pressed = True
                if self.start_time is None:
                    self.start_time = time.time()
            self.clicked_point = None

    def _update_calibrator(self, calibrate_point):
        if self.point_is_pressed and self.start_time is not None:
            if calibrate_point:
                self.calibrator.add_calibration(calibrate_point)
            elapsed = time.time() - self.start_time
            if elapsed >= self.calibrate_time:
                if not self.calibrator.next_point():
                    self.is_calibrating = False
                    cv2.destroyWindow("Calibration")
                else:
                    self.point_is_pressed = False
                    self.start_time = None

    def _draw_calibration_point(self, frame, point):
        color = (0, 0, 255) if self.point_is_pressed else (0, 255, 0)
        cv2.circle(frame, point, self.radius, color, -1)
        cv2.imshow("Calibration", frame)

    def run(self, calibrate_point):
        if not self.is_calibrating:
            return

        frame = np.ones(
            (self.calibrator.screen_height, self.calibrator.screen_width, 3),
            dtype=np.uint8,
        ) * 255

        point = self.calibrator.get_current_point()
        self._draw_calibration_point(frame, point)
        self._handle_clicked_point(point)
        self._update_calibrator(calibrate_point)


class CalibrationManager:
    """Manage calibration process."""

    def __init__(self, calibrator, frame_size):
        self.calibrator = calibrator
        self.f_w, self.f_h = frame_size
        self.z_values_ex = None

    def initialize(self, points):
        """Store initial z-values baseline."""
        self.z_values_ex = self._calculate_z_values(points)

    def _calculate_z_values(self, points):
        ex_points = self.calibrator.get_summary()
        IDd = abs(points["AD"] - ex_points["Am"])
        Sf = (ex_points["Am"] + IDd) / ex_points["Am"]
        return {"IDd": IDd, "Sf": Sf}

    def maybe_recalibrate(self, points):
        """Perform real-time recalibration if head moved significantly."""
        z_values = self._calculate_z_values(points)
        RTModelX, RTModelY = None, None

        if z_values["IDd"] > 0.1:
            if abs(self.z_values_ex["Sf"] - z_values["Sf"]) > 0.1:
                (X, XA), (Y, YA) = self.calibrator.get_regression_data()
                IMm = self.calibrator.get_summary()["Mm"]
                XRi, YRi = self._calculate_scaled_calibration(
                    (X, Y), IMm, z_values["Sf"]
                )
                RTModelX = train_regression_model(XRi, XA)
                RTModelY = train_regression_model(YRi, YA)

        return RTModelX, RTModelY

    def _calculate_scaled_calibration(self, points, IMm, Sf):
        """Scale calibration points for real-time adaptation."""
        X, Y = points
        XRi, YRi = [], []

        for x in X:
            Nx = (IMm[0] + (Sf + 1) / 2) * (IMm[0] - x)
            XRi.append(min(max(Nx, 0), self.f_w))

        for y in Y:
            Ny = (IMm[1] + (Sf + 1) / 2) * (IMm[1] - y)
            YRi.append(min(max(Ny, 0), self.f_h))

        return XRi, YRi
