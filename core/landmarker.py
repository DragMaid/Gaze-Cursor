import mediapipe as mp


class Landmarker:
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    def __init__(self, model_path):
        self.mode_path = model_path

        self.options = self.FaceLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path=model_path),
            running_mode=self.VisionRunningMode.IMAGE)

    def __enter__(self):
        self.landmarker = self.FaceLandmarker.create_from_options(self.options)
        return self.landmarker

    def __exit__(self, *args):
        self.landmarker.close()
