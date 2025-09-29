import cv2
from pathlib import Path
from core.landmarker import Landmarker
from core.head_extractor import HeadExtractor
from core.calibration import CalibratorUI
from core.regression import train_regression_model
import numpy as np


model_path = Path("assets/face_landmarker.task")
landmarker = Landmarker(model_path)
calibrator = CalibratorUI()


def get_lm_points(lm, head_extractor):
    frame = head_extractor.load_frame()
    lm_result = lm.detect(frame)
    points = head_extractor.calculate_points(frame, lm_result)

    if points and head_extractor.view:
        head_extractor.show_points(frame, [point for point in points.values()
                                           if isinstance(point, tuple)])
    return points


def calibrate(lm, head_extractor):
    while True:
        points = get_lm_points(lm, head_extractor)

        calibrator.run(points)

        if not calibrator.is_calibrating:
            break

        if cv2.waitKey(1) == ord('q'):
            break


def train_mp_regression():
    (X, XA), (Y, YA) = calibrator.get_regression_data()

    X = np.array(X).reshape(-1, 1)
    XA = np.array(XA).reshape(-1, 1)
    Y = np.array(Y).reshape(-1, 1)
    YA = np.array(YA).reshape(-1, 1)

    X_model = train_regression_model(X, XA)
    Y_model = train_regression_model(Y, YA)

    return X_model, Y_model


def calculate_z_values(points, calibrator):
    ex_points = calibrator.get_extract_points()
    IDd = abs(points['AD'] - ex_points['Am'])
    Sf = (ex_points['Am'] + IDd) / ex_points['Am']
    return {
        "IDd": IDd,
        "Sf": Sf
    }


def calculate_scaled_calibration(points, IMm, Sf, f_w, f_h):
    XRi = []
    YRi = []
    XNi = points["M"][0]
    for x in XNi:
        Nx = (IMm[0] + (Sf + 1) / 2) * \
            (IMm[0] - x)
        if Nx > f_w:
            Nx = f_w
        if Nx < 0:
            Nx = 0
        XRi.append(Nx)
    YNi = points["M"][1]
    for y in YNi:
        Ny = (IMm[1] + (Sf + 1) / 2) * \
            (IMm[1] - y)
        if Ny > f_h:
            Ny = f_h
        if Ny < 0:
            Ny = 0
        YRi.append(Ny)
    return XRi, YRi


def real_time_calibrate(points, z_values_ex, f_w, f_h):
    z_values = calculate_z_values(points, calibrator)
    RTModelX, RTModelY = None, None

    # Real time re-calibration
    if z_values["IDd"] > 0.1:
        if z_values_ex["Sf"] - z_values["Sf"] > 0.1:
            # WTF I think this is wrong
            (X, XA), (Y, YA) = calibrator.get_calibration_results()
            IMm = calibrator.get_extract_points()["Mm"]
            XRi, YRi = calculate_scaled_calibration(
                (X, Y), IMm, z_values["Sf"], f_w, f_h)
            RTModelX = train_regression_model(XRi, XA)
            RTModelY = train_regression_model(YRi, YA)

    return RTModelX, RTModelY


def main():
    with landmarker as lm, HeadExtractor(view=True) as head_extractor:
        f_w, f_h = head_extractor.get_frame_size()
        s_w, s_h = calibrator.get_screen_size()
        calibrate(lm, head_extractor)
        ModelX, ModelY = train_mp_regression()
        # RTModelX, RTModelY = None, None

        # Initial z_values (no change)
        points = get_lm_points(lm, head_extractor)
        z_values_ex = calculate_z_values(points, calibrator)

        # TODO: maybe change to another threshold
        ht_x = 0.1 * f_w
        ht_y = 0.1 * f_w

        cv2.namedWindow("View", cv2.WND_PROP_FULLSCREEN)
        cv2.resizeWindow("View", 1920, 1080)

        while True:
            points = get_lm_points(lm, head_extractor)
            Gm = calibrator.get_extract_points()["Gm"]
            Hm = [points["G"][0] - Gm[0], points["G"][1] - Gm[1]]
            RTModelX, RTModelY = real_time_calibrate(
                points, z_values_ex, f_w, f_h)

            # If the 2 models are updated means there's head movement
            x, y = points["M"]
            x = np.array(x).reshape(-1, 1)
            y = np.array(y).reshape(-1, 1)
            if RTModelX and RTModelY:
                Sx = RTModelX.predict(x)
                Sy = RTModelY.predict(y)

            elif Hm[0] > ht_x or Hm[1] < ht_y:
                Sx = ModelX.predict(x)
                Sy = ModelY.predict(y)
                Sx = Sx - Hm[0]
                Sy = Sy - Hm[1]

            else:
                Sx = ModelX.predict(x)
                Sy = ModelY.predict(y)
                Sx = Sx - Hm[0] * 1.15
                Sy = Sy - Hm[1] * 1.15

            cx = int(Sx[0].ravel()[0])
            cy = int(Sy[0].ravel()[0])

            frame = np.ones((1080, 1920, 3), dtype=np.uint8) * 255

            cv2.circle(frame, center=(cx, cy), radius=50,
                       color=(0, 255, 0), thickness=2)

            cv2.imshow("View", frame)

            if cv2.waitKey(1) == ord('q'):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
