def convert_to_coordinates(normalized_coords, image_size):
    n_x, n_y = normalized_coords
    x, y = (n_x * image_size[1]), (n_y * image_size[0])
    return x, y
