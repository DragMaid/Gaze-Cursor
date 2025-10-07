from core.regression import train_regression_model
from core.calibration import OpenCVCalibratorUI, Calibrator
from core.head_extractor import HeadExtractor
from core.landmarker import Landmarker
from core.ui.utils import calculate_euclidian_distance
from pathlib import Path
import numpy as np
import cv2


# --------------------
# Configuration
# --------------------
MODEL_PATH = Path("assets/face_landmarker.task")
WINDOW_NAME = "View"
SCREEN_SIZE = (1920, 1080)
HEAD_THRESHOLD_RATIO = 0.1  # % of frame size to tolerate


# --------------------
# Helper Functions
# --------------------
def get_lm_points(lm, head_extractor):
    """Capture a frame and extract landmark points."""
    frame = head_extractor.read()
    lm_result = lm.detect(frame)
    points = head_extractor.get_points(frame, lm_result)
    if head_extractor.view:
        head_extractor.show(frame)
    return points


def get_click(points):
    """Calculate which eye is blinking to register mouse click."""
    D = calculate_euclidian_distance
    RLIM = (D(*points["REVS1"]) + D(*points["REVS2"])) * D(*points["REHS"])
    LLIM = (D(*points["LEVS1"]) + D(*points["LEVS2"])) * D(*points["LEHS"])
    RIM = LLIM / RLIM

    # return RIM
    if RIM <= 0.6:
        return "left"

    if RIM > 1.5:
        return "right"

    return False


def calibrate(calibrator, lm, head_extractor):
    """Run calibration UI until complete or quit."""
    while True:
        points = get_lm_points(lm, head_extractor)

        calibrator.run(points)

        if not calibrator.is_calibrating:
            break

        if cv2.waitKey(1) == ord("q"):
            break


def train_models(calibrator):
    """Train regression models for X and Y mappings."""
    (X, XA), (Y, YA) = calibrator.get_regression_data()
    X, XA = np.array(X).reshape(-1, 1), np.array(XA).reshape(-1, 1)
    Y, YA = np.array(Y).reshape(-1, 1), np.array(YA).reshape(-1, 1)

    return (
        train_regression_model(X, XA),
        train_regression_model(Y, YA)
    )


# def draw_cursor(frame, cx, cy, radius=50, color=(0.255, 0)):
    # """Draw the green gaze cursor on a white canvas."""
    # cv2.circle(frame, (cx, cy), radius=50, color=(0, 255, 0), thickness=2)


# --------------------
# Real-Time Calibration Manager
# --------------------
class CalibrationManager:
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
            if self.z_values_ex["Sf"] - z_values["Sf"] > 0.1:
                (X, XA), (Y, YA) = self.calibrator.get_calibration_results()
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


# --------------------
# Main Loop
# --------------------
def main():
    landmarker = Landmarker(MODEL_PATH)
    calibrator = Calibrator(size=SCREEN_SIZE)
    calibrator_ui = OpenCVCalibratorUI(calibrator)

    with landmarker as lm, HeadExtractor(view=True) as head_extractor:
        f_w, f_h = head_extractor.get_frame_size()

        # Calibration phase
        calibrate(calibrator_ui, lm, head_extractor)
        ModelX, ModelY = train_models(calibrator)

        # Initialize recalibration manager
        points = get_lm_points(lm, head_extractor)
        calib_mgr = CalibrationManager(calibrator, (f_w, f_h))
        calib_mgr.initialize(points)

        # Movement threshold
        ht_x, ht_y = HEAD_THRESHOLD_RATIO * f_w, HEAD_THRESHOLD_RATIO * f_h

        # Setup display
        cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
        cv2.resizeWindow(WINDOW_NAME, *SCREEN_SIZE)

        # Main loop
        while True:
            points = get_lm_points(lm, head_extractor)
            if not points:
                continue

            Gm = calibrator.get_summary()["Gm"]
            Hm = [points["G"][0] - Gm[0], points["G"][1] - Gm[1]]

            RTModelX, RTModelY = calib_mgr.maybe_recalibrate(points)

            # Predict gaze
            x = np.array(points["M"][0]).reshape(-1, 1)
            y = np.array(points["M"][1]).reshape(-1, 1)

            if RTModelX and RTModelY:
                Sx, Sy = RTModelX.predict(x), RTModelY.predict(y)
            elif Hm[0] > ht_x or Hm[1] < ht_y:
                Sx, Sy = ModelX.predict(x) - Hm[0], ModelY.predict(y) - Hm[1]
            else:
                Sx, Sy = ModelX.predict(
                    x) - Hm[0] * 1.15, ModelY.predict(y) - Hm[1] * 1.15

            cx, cy = int(Sx[0].ravel()[0]), int(Sy[0].ravel()[0])

            click = get_click(points)

            thickness = 2
            color = (0, 255, 0)
            if click == "right":
                color = (255, 0, 0)
                thickness = -1
            elif click == "left":
                color = (255, 255, 0)
                thickness = -1

            # Render
            frame = np.ones(
                (SCREEN_SIZE[1], SCREEN_SIZE[0], 3), dtype=np.uint8) * 255
            cv2.circle(frame, (cx, cy), radius=50,
                       color=color, thickness=thickness)
            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
