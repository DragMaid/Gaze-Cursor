import numpy as np


def convert_to_coordinates(normalized_coords, image_size):
    n_x, n_y = normalized_coords
    x, y = (n_x * image_size[1]), (n_y * image_size[0])
    return x, y


def calculate_mid_point(point1, point2):
    a = np.array(tuple(float(c) for c in point1))
    b = np.array(tuple(float(c) for c in point2))
    return (a + b) / 2


def calculate_euclidian_distance(point1, point2):
    a = np.array(tuple(float(c) for c in point1))
    b = np.array(tuple(float(c) for c in point2))
    return np.linalg.norm(a - b)
