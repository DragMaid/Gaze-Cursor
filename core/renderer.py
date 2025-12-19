import cv2
import numpy as np


class HeadClickRenderer:
    """Displays cursor, labeled target points, and handles collision detection."""

    def __init__(self, screen_size, target_points):
        self.screen_size = screen_size
        self.target_points = target_points
        self.num_points = len(target_points)
        self.completed_points = [False] * self.num_points
        self.current_point_idx = 0
        self.radius = 50

    def render(self, cx, cy, click_direction):
        """Draw the cursor, labeled target points, and return index if clicked on current target."""
        frame = np.ones(
            (self.screen_size[1], self.screen_size[0], 3), dtype=np.uint8) * 255

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        font_thickness = 2

        # Draw target points with labels
        for idx, (tx, ty) in enumerate(self.target_points):
            if self.completed_points[idx]:
                color = (0, 255, 0)  # Completed points: green
            elif idx == self.current_point_idx:
                color = (0, 0, 255)  # Current point: red
            else:
                color = (100, 100, 100)  # Future points: gray

            # Draw circle
            cv2.circle(frame, (tx, ty), 30, color, 2)

            # Draw label number
            label_text = str(idx + 1)
            text_size = cv2.getTextSize(
                label_text, font, font_scale, font_thickness)[0]
            text_x = tx - text_size[0] // 2
            text_y = ty + text_size[1] // 2
            cv2.putText(frame, label_text, (text_x, text_y),
                        font, font_scale, color, font_thickness)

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

        # Check collision only with the current target
        clicked_idx = None
        if click_direction:
            tx, ty = self.target_points[self.current_point_idx]
            distance = np.hypot(cx - tx, cy - ty)
            if distance < self.radius:
                clicked_idx = self.current_point_idx
                self.completed_points[self.current_point_idx] = True
                # Move to next target, clamp at last
                self.current_point_idx = min(
                    self.current_point_idx + 1, self.num_points - 1)

        cv2.imshow("HeadClickEnv", frame)
        return clicked_idx
