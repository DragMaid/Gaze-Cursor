class VelocityLimiter:
    """Clamp the cursor speed so it doesn't jump everywhere when user blinks."""

    def __init__(self, max_px_per_frame=40):
        self.prev_x = None
        self.prev_y = None
        self.max_d = max_px_per_frame

    def apply(self, x, y):
        if self.prev_x is None:
            self.prev_x, self.prev_y = x, y
            return x, y

        dx = x - self.prev_x
        dy = y - self.prev_y

        mag = (dx**2 + dy**2) ** 0.5
        if mag > self.max_d:
            scale = self.max_d / mag
            x = int(self.prev_x + dx * scale)
            y = int(self.prev_y + dy * scale)

        self.prev_x, self.prev_y = x, y
        return x, y
