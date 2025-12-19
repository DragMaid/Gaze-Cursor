import numpy as np
import cv2


class HeadClickRenderer:
    """Displays cursor, target points, and handles collision detection."""

    def __init__(self, screen_size, target_points):
        self.screen_size = screen_size
        self.target_points = target_points
        self.num_points = len(target_points)
        self.completed_points = [False] * self.num_points
        self.current_point_idx = 0
        self.radius = 50

    def render(self, cx, cy, click_direction):
        """Draw the cursor and target points, returns index if clicked on a target."""
        frame = np.ones(
            (self.screen_size[1], self.screen_size[0], 3), dtype=np.uint8) * 255

        # Draw target points
        for idx, (tx, ty) in enumerate(self.target_points):
            color = (0, 255, 0) if self.completed_points[idx] else (0, 0, 255)
            cv2.circle(frame, (tx, ty), 30, color, 2)

        # Draw cursor
        thickness = 2
        color = (0, 255, 0)
        if click_direction == "right":
            color = (255, 0, 0)
            thickness = -1
        elif click_direction == "left":
            color = (255, 255, 0)
            thickness = -1
        cv2.circle(frame, (cx, cy), self.radius, color, thickness)

        # Check collision
        clicked_idx = None
        if click_direction:
            tx, ty = self.target_points[self.current_point_idx]
            distance = np.hypot(cx - tx, cy - ty)
            if distance < self.radius:
                clicked_idx = self.current_point_idx
                self.completed_points[self.current_point_idx] = True
                self.current_point_idx = min(
                    self.current_point_idx + 1, self.num_points - 1)

        cv2.imshow("HeadClickEnv", frame)
        return clicked_idx
