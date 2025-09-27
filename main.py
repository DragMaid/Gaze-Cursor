import cv2
from pathlib import Path
from core.landmarker import Landmarker
from core.head_extractor import HeadExtractor
from core.ui.utils import draw_points_on_image


model_path = Path("assets/face_landmarker.task")
landmarker = Landmarker(model_path)


def main():

    cv2.namedWindow("Picture", cv2.WND_PROP_FULLSCREEN)

    with landmarker as lm, HeadExtractor() as head_extractor:
        while True:
            frame = head_extractor.load_frame()

            lm_result = lm.detect(frame)

            points = head_extractor.calculate_points(frame, lm_result)

            # Image visualization
            if points:
                annotated_image = draw_points_on_image(
                    frame.numpy_view(), [point for point in points])

                cv2.imshow("Picture", cv2.cvtColor(
                    annotated_image, cv2.COLOR_RGB2BGR))

            if cv2.waitKey(1) == ord('q'):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
