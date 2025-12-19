from core.regression import train_regression_model
from core.calibration import OpenCVCalibratorUI, Calibrator, CalibrationManager
from core.head_extractor import HeadExtractor
from core.landmarker import Landmarker
from core.click_detector import ClickDetector
from core.smoother import CursorSmoother
from core.velocity_limiter import VelocityLimiter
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
CLICK_TIME_THRESHOLD_MS = 300
CALIBRATE_TIME_SECS = 0
EYE_CLOSE_THRESHOLD = 0.1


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


def calibrate(calibrator, lm, head_extractor):
    """Run calibration UI until complete or quit."""
    while True:
        points = get_lm_points(lm, head_extractor)

        calibrator.run(points)

        if not calibrator.is_calibrating:
            break

        if cv2.waitKey(1) == ord("q"):
            break


# --------------------
# Main Loop
# --------------------
def main():
    landmarker = Landmarker(MODEL_PATH)
    calibrator = Calibrator(size=SCREEN_SIZE)
    calibrator_ui = OpenCVCalibratorUI(
        calibrator, calibrate_time=CALIBRATE_TIME_SECS)

    with landmarker as lm, HeadExtractor(view=True) as head_extractor:
        f_w, f_h = head_extractor.get_frame_size()

        # Calibration phase
        calibrate(calibrator_ui, lm, head_extractor)

        (X, XA), (Y, YA) = calibrator.get_regression_data()
        ModelX = train_regression_model(X, XA)
        ModelY = train_regression_model(Y, YA)

        # Initialize recalibration manager
        points = get_lm_points(lm, head_extractor)
        calib_mgr = CalibrationManager(calibrator, (f_w, f_h))
        calib_mgr.initialize(points)

        # Click Detector
        click_det = ClickDetector(CLICK_TIME_THRESHOLD_MS, EYE_CLOSE_THRESHOLD)
        smoother = CursorSmoother()
        limiter = VelocityLimiter(max_px_per_frame=50)

        # Movement threshold
        ht_x, ht_y = HEAD_THRESHOLD_RATIO * f_w, HEAD_THRESHOLD_RATIO * f_h

        # Setup display
        cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
        cv2.resizeWindow(WINDOW_NAME, *SCREEN_SIZE)

        cx, cy = SCREEN_SIZE[0] // 2, SCREEN_SIZE[1] // 2
        click_in_progress = False

        # Main loop
        while True:
            points = get_lm_points(lm, head_extractor)
            if not points:
                continue

            click_direction, eye_close_state = click_det.get_click(points)

            if click_direction and not click_in_progress:
                click_in_progress = True

            if not eye_close_state and not click_in_progress:
                Gm = calibrator.get_summary()["Gm"]
                Hm = [points["G"][0] - Gm[0], points["G"][1] - Gm[1]]

                RTModelX, RTModelY = calib_mgr.maybe_recalibrate(points)

                # Predict gaze
                x = np.array(points["M"][0]).reshape(-1, 1)
                y = np.array(points["M"][1]).reshape(-1, 1)

                if RTModelX and RTModelY:
                    Sx = RTModelX.predict(x)
                    Sy = RTModelY.predict(y)
                elif abs(Hm[0]) > ht_x or abs(Hm[1]) > ht_y:
                    Sx = ModelX.predict(x) - Hm[0]
                    Sy = ModelY.predict(y) - Hm[1]
                else:
                    Sx = ModelX.predict(x) - Hm[0] * 1.15
                    Sy = ModelY.predict(y) - Hm[1] * 1.15

                cx, cy = int(Sx[0].ravel()[0]), int(Sy[0].ravel()[0])
                cx, cy = smoother.update(cx, cy)
                cx, cy = limiter.apply(cx, cy)

            if not eye_close_state:
                click_in_progress = False

            thickness = 2
            color = (0, 255, 0)
            if click_direction == "right":
                color = (255, 0, 0)
                thickness = -1
            elif click_direction == "left":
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
