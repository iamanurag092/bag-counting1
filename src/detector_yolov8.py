# src/detector_yolov8.py
"""
Minimal YOLOv8 detector wrapper using ultralytics.YOLO
Returns detections in [x1,y1,x2,y2,conf,class] format (pixel coords)
"""
from ultralytics import YOLO
import numpy as np

class YOLOv8Detector:
    def __init__(self, weights="yolov8n.pt", device="cpu", conf=0.25, imgsz=640):
        """
        weights: path to .pt weights or 'yolov8n.pt'
        device: 'cpu' or 'cuda:0'
        conf: confidence threshold
        imgsz: inference size
        """
        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz

    def predict(self, frame):
        """
        frame: numpy ndarray (BGR as OpenCV gives)
        returns: list of detections: [x1,y1,x2,y2,conf,class_id]
        """
        # ultralytics returns results for list inputs; pass frame directly
        res = self.model.predict(source=frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)
        if len(res) == 0:
            return []
        r = res[0]
        # r.boxes holds bounding boxes
        detections = []
        if hasattr(r, "boxes") and r.boxes is not None:
            boxes = r.boxes
            for b in boxes:
                xyxy = b.xyxy[0].cpu().numpy() if hasattr(b.xyxy[0], 'cpu') else np.array(b.xyxy[0])
                conf = float(b.conf[0]) if hasattr(b, "conf") else float(b.conf)
                cls = int(b.cls[0]) if hasattr(b, "cls") else int(b.cls)
                x1,y1,x2,y2 = map(int, xyxy.tolist())
                detections.append([x1,y1,x2,y2,conf,cls])
        return detections
