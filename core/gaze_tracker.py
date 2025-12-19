import cv2
import numpy as np
from core.utils import get_lm_points
from core.click_detector import ClickDetector
from core.smoother import CursorSmoother
from core.velocity_limiter import VelocityLimiter


class GazeTracker:
    """Predicts gaze position from landmarks, handles clicks and eye state."""

    def __init__(self, lm, head_extractor, calibrator, calib_mgr,
                 ModelX, ModelY, click_time_threshold=300, eye_close_threshold=0.1,
                 head_threshold_ratio=0.1):
        self.lm = lm
        self.head_extractor = head_extractor
        self.calibrator = calibrator
        self.calib_mgr = calib_mgr
        self.ModelX = ModelX
        self.ModelY = ModelY

        self.click_det = ClickDetector(click_time_threshold, eye_close_threshold)
        self.smoother = CursorSmoother()
        self.limiter = VelocityLimiter(max_px_per_frame=50)
        self.head_threshold_ratio = head_threshold_ratio

        self.cx, self.cy = 0, 0
        self.click_in_progress = False

    def update(self):
        """Update gaze cursor based on current frame landmarks."""
        points = get_lm_points(self.lm, self.head_extractor)
        if not points:
            return self.cx, self.cy, False, None

        click_direction, eye_close_state = self.click_det.get_click(points)

        if click_direction and not self.click_in_progress:
            self.click_in_progress = True

        # Update gaze only if eyes are open and not clicking
        if not eye_close_state and not self.click_in_progress:
            Gm = self.calibrator.get_summary()["Gm"]
            Hm = [points["G"][0] - Gm[0], points["G"][1] - Gm[1]]

            RTModelX, RTModelY = self.calib_mgr.maybe_recalibrate(points)

            x = np.array(points["M"][0]).reshape(-1, 1)
            y = np.array(points["M"][1]).reshape(-1, 1)

            if RTModelX and RTModelY:
                Sx = RTModelX.predict(x)
                Sy = RTModelY.predict(y)
            elif abs(Hm[0]) > self.head_threshold_ratio * self.head_extractor.frame_w \
                    or abs(Hm[1]) > self.head_threshold_ratio * self.head_extractor.frame_h:
                Sx = self.ModelX.predict(x) - Hm[0]
                Sy = self.ModelY.predict(y) - Hm[1]
            else:
                Sx = self.ModelX.predict(x) - Hm[0] * 1.15
                Sy = self.ModelY.predict(y) - Hm[1] * 1.15

            self.cx, self.cy = int(Sx[0].ravel()[0]), int(Sy[0].ravel()[0])
            self.cx, self.cy = self.smoother.update(self.cx, self.cy)
            self.cx, self.cy = self.limiter.apply(self.cx, self.cy)

        if not eye_close_state:
            self.click_in_progress = False

        return self.cx, self.cy, eye_close_state, click_direction


