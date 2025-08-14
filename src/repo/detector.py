# detector.py
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Union

class FaceDetector:
    def __init__(self, model_path: str = "yolov8n-face.pt", conf_threshold: float = 0.25):
        """
        Initializes the YOLOv8 face detector.
        
        Args:
            model_path: Path to YOLOv8 face model weights.
            conf_threshold: Minimum confidence threshold for detections.
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect_faces(self, image_input: Union[str, np.ndarray]) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image.
        
        Args:
            image_input: Path to the image file or a NumPy array (BGR).
        
        Returns:
            A list of bounding boxes in (x1, y1, x2, y2) format.
        """
        # Load image if path is given
        if isinstance(image_input, str) or isinstance(image_input, Path):
            if not Path(image_input).exists():
                raise FileNotFoundError(f"Image not found: {image_input}")
            image = cv2.imread(str(image_input))
        elif isinstance(image_input, np.ndarray):
            image = image_input
        else:
            raise ValueError("image_input must be a file path or NumPy array")

        if image is None:
            raise ValueError("Could not load image or image is empty")

        # Run YOLOv8 detection
        results = self.model(image)[0]

        bboxes = []
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                if float(box.conf) >= self.conf_threshold:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    bboxes.append((x1, y1, x2, y2))

        return bboxes

    def draw_faces(self, image_input: Union[str, np.ndarray], bboxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
        """
        Draw bounding boxes on the image.
        
        Args:
            image_input: Path or NumPy array of the image.
            bboxes: List of bounding boxes.
        
        Returns:
            Image with bounding boxes drawn.
        """
        if isinstance(image_input, str) or isinstance(image_input, Path):
            image = cv2.imread(str(image_input))
        elif isinstance(image_input, np.ndarray):
            image = image_input.copy()
        else:
            raise ValueError("image_input must be a file path or NumPy array")

        if image is None:
            raise ValueError("Could not load image for drawing")

        for (x1, y1, x2, y2) in bboxes:
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        return image


if __name__ == "__main__":
    detector = FaceDetector(model_path="yolov8n-face.pt", conf_threshold=0.4)

    image_path = "test.jpg"  # Replace with your image
    faces = detector.detect_faces(image_path)
    print("Detected faces:", faces)

    output_img = detector.draw_faces(image_path, faces)
    cv2.imshow("Faces", output_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
