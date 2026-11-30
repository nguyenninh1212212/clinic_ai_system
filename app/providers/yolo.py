from pathlib import Path

from app.core.config import get_settings


class YoloDetector:
    """Optional local object detector. Install the vision extra and configure a reviewed weights file."""

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.yolo_model_path:
            raise RuntimeError("YOLO_MODEL_PATH is not configured")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install the optional ultralytics package to enable YOLO detection") from exc
        self.model = YOLO(settings.yolo_model_path)

    def detect(self, image_path: str) -> list[dict]:
        predictions = self.model.predict(source=image_path, verbose=False)
        output = []
        for prediction in predictions:
            for box in prediction.boxes:
                output.append({"label": prediction.names[int(box.cls[0])],
                               "confidence": float(box.conf[0]),
                               "box_xyxy": [float(value) for value in box.xyxy[0].tolist()]})
        return output
