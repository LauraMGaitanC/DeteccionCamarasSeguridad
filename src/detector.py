
import os
from typing import List, Dict, Any
import numpy as np
import cv2
from ultralytics import YOLO

DEFAULT_MODEL_PATH = os.getenv("MODEL_PATH", "models/yolo-weapon-detection.pt")
FALLBACK_MODEL = "yolov8n.pt"

class WeaponDetector:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, conf: float = 0.35, iou: float = 0.45):
        
        path = model_path if os.path.exists(model_path) else FALLBACK_MODEL
        print(f"[DEBUG] Cargando modelo YOLO desde: {path}")
        self.model = YOLO(path)
        self.conf = conf
        self.iou = iou

    def detect(self, frame) -> List[Dict[str, Any]]:
        results = self.model.predict(source=frame, conf=self.conf, iou=self.iou, imgsz=640, verbose=False)
        dets = []
        if not results:
            return dets
        r = results[0]
        names = r.names
        if r.boxes is None:
            return dets
        for b in r.boxes:
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            c = int(b.cls[0].item())
            name = names.get(c, str(c))
            conf = float(b.conf[0].item()) if hasattr(b, "conf") else 0.0
            dets.append({"cls": c, "name": name, "conf": conf, "bbox": xyxy})
        return dets
