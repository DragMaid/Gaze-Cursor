import cv2
from pathlib import Path
from core.landmarker import Landmarker
from core.head_extractor import HeadExtractor
from core.calibration import Calibrator, OpenCVCalibratorUI, CalibrationManager
from core.regression import train_regression_model
from core.utils import calibrate, get_lm_points
from core.gaze_tracker import GazeTracker
from core.renderer import HeadClickRenderer


# --------------------
# Configuration
# --------------------
MODEL_PATH = Path("assets/face_landmarker.task")
SCREEN_SIZE = (1920, 1080)
CLICK_TIME_THRESHOLD_MS = 300
CALIBRATION_TIME_SECS = 3
EYE_CLOSE_THRESHOLD = 0.1
HEAD_THRESHOLD_RATIO = 0.1
NUM_POINTS = 6


def main():
    # Initialize Landmarker and Calibrator
    landmarker = Landmarker(MODEL_PATH)
    calibrator = Calibrator(size=SCREEN_SIZE)
    calibrator_ui = OpenCVCalibratorUI(
        calibrator, calibrate_time=CALIBRATION_TIME_SECS)

    # Define 6 target points
    margin = 200
    w, h = SCREEN_SIZE
    target_points = [
        (margin, margin),
        (w // 2, margin),
        (w - margin, margin),
        (margin, h - margin),
        (w // 2, h - margin),
        (w - margin, h - margin),
    ]

    with landmarker as lm, HeadExtractor(view=True) as head_extractor:
        f_w, f_h = head_extractor.get_frame_size()

        # Calibration phase
        calibrate(calibrator_ui, lm, head_extractor)

        # Train gaze regression models
        (X, XA), (Y, YA) = calibrator.get_regression_data()
        ModelX = train_regression_model(X, XA)
        ModelY = train_regression_model(Y, YA)

        # Initialize recalibration manager
        points = get_lm_points(lm, head_extractor)
        calib_mgr = CalibrationManager(calibrator, (f_w, f_h))
        calib_mgr.initialize(points)

        # Initialize GazeTracker and Renderer
        gaze_tracker = GazeTracker(
            lm, head_extractor, calibrator, calib_mgr,
            ModelX, ModelY,
            click_time_threshold=CLICK_TIME_THRESHOLD_MS,
            eye_close_threshold=EYE_CLOSE_THRESHOLD,
            head_threshold_ratio=HEAD_THRESHOLD_RATIO,
        )
        renderer = HeadClickRenderer(SCREEN_SIZE, target_points)

        # Display setup
        cv2.namedWindow("HeadClickEnv", cv2.WND_PROP_FULLSCREEN)
        cv2.resizeWindow("HeadClickEnv", *SCREEN_SIZE)

        # Main loop
        while True:
            # Update gaze cursor
            cx, cy, eye_closed, click_dir = gaze_tracker.update()

            # Render cursor and targets, check collisions
            renderer.render(cx, cy, click_dir)

            # Exit on 'q'
            if cv2.waitKey(1) == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
