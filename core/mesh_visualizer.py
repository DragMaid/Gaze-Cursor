import numpy as np
import mediapipe as mp
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2


class MeshVisualizer:
    def draw_landmarks_on_image(self, rgb_image, detection_result):
        face_landmarks_list = detection_result.face_landmarks
        annotated_image = np.copy(rgb_image)

        # Loop through the detected faces to visualize.
        for idx in range(len(face_landmarks_list)):
            face_landmarks = face_landmarks_list[idx]

            # Draw the face landmarks.
            face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
            face_landmarks_proto.landmark.extend([
                landmark_pb2.NormalizedLandmark(
                    x=landmark.x, y=landmark.y, z=landmark.z)
                for landmark in face_landmarks
            ])

            self.draw_irises(face_landmarks_proto, annotated_image)
            # self.draw_tesselation(face_landmarks_proto, annotated_image)
            # self.draw_contours(face_landmarks_proto, annotated_image)

            return annotated_image

    @staticmethod
    def draw_tesselation(landmark_list, annotated_image):
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=landmark_list,
            connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_tesselation_style())

    @staticmethod
    def draw_contours(landmark_list, annotated_image):
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=landmark_list,
            connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_contours_style())

    @staticmethod
    def draw_irises(landmark_list, annotated_image):
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=landmark_list,
            connections=mp.solutions.face_mesh.FACEMESH_IRISES,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_iris_connections_style())
