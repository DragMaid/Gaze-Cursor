from core.ui.utils import calculate_euclidian_distance
from datetime import datetime


class ClickDetector:
    """Detects for clicks and act as state machine."""

    def __init__(self, click_time_threshold, eye_close_threshold):
        self.dt = -1  # -1 indicate not initialized yet
        self.first_click = True
        self.click_time_threshold = click_time_threshold
        self.eye_close_threshold = eye_close_threshold

    def get_eye_openness(self, points):
        """Compute vertical/horizontal ratio for an eye"""
        D = calculate_euclidian_distance
        R_O = ((D(*points["REVS1"]) + D(*points["REVS2"])) /
               2) / (D(*points["REHS"]) + 1e-6)
        L_O = ((D(*points["LEVS1"]) + D(*points["LEVS2"])) /
               2) / (D(*points["LEHS"]) + 1e-6)
        return R_O, L_O

    def get_click(self, points):
        """Calculate which eye is blinking to register mouse click."""
        R_O, L_O = self.get_eye_openness(points)
        RIM = R_O / (L_O + 1e-6)

        click_direction = False
        if RIM <= 0.6:
            click_direction = "left"
        elif RIM > 1.5:
            click_direction = "right"

        # determine generic state (pause cursor) if either eye is small
        eyes_closed_state = L_O < self.eye_close_threshold or R_O < self.eye_close_threshold
        print(L_O, R_O)

        # click_direction management
        if eyes_closed_state:
            if self.first_click:
                self.dt = datetime.now()
                self.first_click = False
                click_direction = False
            else:
                ms = (datetime.now() - self.dt).total_seconds() * 1000
                click_direction = click_direction if ms > self.click_time_threshold else False
        else:
            self.dt = -1
            self.first_click = True

        return click_direction, eyes_closed_state
