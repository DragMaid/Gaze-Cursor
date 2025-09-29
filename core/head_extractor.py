from core.ui.utils import convert_to_coordinates, draw_points_on_image
from math import sqrt, pow
import mediapipe as mp
import cv2


class HeadExtractor:
    def __init__(self, name="Head view", view=False):
        self.view = view
        self.name = name
        self._setup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.cap.release()

    def _setup(self):
        if self.view:
            cv2.namedWindow(self.name)
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Cannot open camera")
            raise
        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def get_frame_size(self):
        return self.frame_w, self.frame_h

    @staticmethod
    def calculate_points(mp_image, lm_res):
        img = mp_image.numpy_view()

        LII = [474, 476]  # Left Iris Index
        RII = [469, 471]  # Right Iris Index
        GI = 9  # Glabella index

        if not lm_res.face_landmarks:
            return

        lm_res = lm_res.face_landmarks[0]

        LI = [convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in LII]
        RI = [convert_to_coordinates(
            (lm_res[idx].x, lm_res[idx].y), img.shape) for idx in RII]
        G = convert_to_coordinates((lm_res[GI].x, lm_res[GI].y), img.shape)

        LIC = ((LI[0][0] + LI[1][0]) / 2, (LI[0][1] + LI[1][1]) / 2)
        RIC = ((RI[0][0] + RI[1][0]) / 2, (RI[0][1] + RI[1][1]) / 2)
        M = ((LIC[0] + RIC[0]) / 2, (LIC[1] + RIC[1]) / 2)

        LID = sqrt(pow(LI[0][0] - LI[1][0], 2) + pow(LI[0][1] - LI[1][1], 2))
        RID = sqrt(pow(RI[0][0] - RI[1][0], 2) + pow(RI[0][1] - RI[1][1], 2))

        AD = (LID + RID) / 2

        return {
            "LIC": LIC,
            "RIC": RIC,
            "G": G,
            "M": M,
            "AD": AD
        }

    def load_frame(self):
        success, frame = self.cap.read()

        if not success:
            print("Can't receive frame (stream end?). Exiting ...")
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        return mp_image

    def show_points(self, frame, points):
        if not self.view:
            raise Exception("View was not enabled")

        annotated_image = draw_points_on_image(
            frame.numpy_view(), [point for point in points])

        cv2.imshow(self.name, cv2.cvtColor(
            annotated_image, cv2.COLOR_RGB2BGR))
