from core.ui.utils import convert_to_coordinates
import mediapipe as mp
import cv2


class HeadExtractor:
    def __init__(self):
        self._setup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.cap.release()

    def _setup(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Cannot open camera")
            raise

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

        return LIC, RIC, G, M

    def load_frame(self):
        success, frame = self.cap.read()

        if not success:
            print("Can't receive frame (stream end?). Exiting ...")
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        return mp_image
