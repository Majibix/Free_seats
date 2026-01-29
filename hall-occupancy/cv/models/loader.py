from ultralytics import YOLO

_model = None

def get_model():
    global _model
    if _model is None:
        try:
            _model = YOLO("yolov8s.pt")  # лучше по стульям
        except Exception:
            _model = YOLO("yolov8n.pt")  # запасной вариант
    return _model
