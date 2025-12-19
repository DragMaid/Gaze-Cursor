import mediapipe as mp


class Landmarker:
    """Define all the face landmarks."""

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    def __init__(self, model_path):
        self.mode_path = model_path

        self.options = self.FaceLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path=model_path),
            running_mode=self.VisionRunningMode.IMAGE)

        self.LEFT_EYE_LANDMARKS = [463, 398, 384, 385, 386, 387,
                                   388, 466, 263, 249, 390, 373,
                                   374, 380, 381, 382, 362]

        self.RIGHT_EYE_LANDMARKS = [33, 246, 161, 160, 159, 158,
                                    157, 173, 133, 155, 154, 153,
                                    145, 144, 163, 7]

        self.LEFT_IRIS_LANDMARKS = [474, 475, 477, 476]
        self.RIGHT_IRIS_LANDMARKS = [469, 470, 471, 472]

        self.NOSE_LANDMARKS = [193, 168, 417, 122, 351,
                               196, 419, 3, 248, 236,
                               456, 198, 420, 131, 360,
                               49, 279, 48, 278, 219,
                               439, 59, 289, 218, 438,
                               237, 457, 44, 19, 274]

        self.MOUTH_LANDMARKS = [0, 267, 269, 270, 409,
                                306, 375, 321, 405, 314,
                                17, 84, 181, 91, 146,
                                61, 185, 40, 39, 37]

    def __enter__(self):
        self.landmarker = self.FaceLandmarker.create_from_options(self.options)
        return self.landmarker

    def __exit__(self, *args):
        self.landmarker.close()
