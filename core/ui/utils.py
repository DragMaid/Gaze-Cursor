import numpy as np
import cv2


def draw_points_on_image(rgb_image,
                         points,
                         color=(0, 255, 0),
                         radius=2):
    """
    Draw specific landmark points on the image.

    Args:
        rgb_image: np.ndarray, the input image (RGB).
        points: list of tuples containing the coordinates
        color: tuple, BGR color for the points.
        radius: int, circle radius.
    """
    annotated_image = np.copy(rgb_image)

    if points:
        for point in points:
            x, y = point
            cv2.circle(annotated_image, (int(x), int(y)),
                       int(radius), color, -1)

    return annotated_image


def convert_to_coordinates(normalized_coords, image_size):
    n_x, n_y = normalized_coords
    x, y = (n_x * image_size[1]), (n_y * image_size[0])
    return x, y
