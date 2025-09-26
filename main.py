import cv2
import mediapipe as mp
from pathlib import Path
from core.landmarker import Landmarker
from core.mesh_visualizer import MeshVisualizer


image_path = Path("assets/business-person.png")
mp_image = mp.Image.create_from_file(str(image_path))

model_path = Path("assets/face_landmarker.task")
landmarker = Landmarker(model_path)
with landmarker as lm:
    result = lm.detect(mp_image)

mesh_visualizer = MeshVisualizer()
annotated_image = mesh_visualizer.draw_landmarks_on_image(
    mp_image.numpy_view(), result)

cv2.imshow("Picture", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
cv2.destroyAllWindows()
