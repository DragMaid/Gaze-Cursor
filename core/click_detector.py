from core.ui.utils import calculate_euclidian_distance
from datetime import datetime


class ClickDetector:
    """Detects for clicks and act as state machine."""

    def __init__(self, click_time_threshold):
        self.dt = -1  # -1 indicate not initialized yet
        self.first_click = True
        self.click_time_threshold = click_time_threshold

    def get_click(self, points):
        """Calculate which eye is blinking to register mouse click."""
        state = False
        D = calculate_euclidian_distance
        RLIM = (D(*points["REVS1"]) + D(*points["REVS2"])) * D(*points["REHS"])
        LLIM = (D(*points["LEVS1"]) + D(*points["LEVS2"])) * D(*points["LEHS"])
        RIM = LLIM / RLIM

        # return RIM
        if RIM <= 0.6:
            state = "left"

        elif RIM > 1.5:
            state = "right"

        # state management
        if state:
            if self.first_click:
                self.dt = datetime.now()
                self.first_click = False
                state = False
            else:
                ms = (datetime.now() - self.dt).total_seconds() * 1000
                state = state if ms > self.click_time_threshold else False
        else:
            self.dt = -1
            self.first_click = True

        return state
