# tracker_bytetrack.py
# YOLOv8 Built-in BoT-SORT Tracker Wrapper (Windows-Friendly)

from ultralytics import YOLO
import numpy as np


class ByteTrackWrapper:
    """
    Wrapper class that uses YOLOv8's internal BoT-SORT tracker.
    No external libraries, no C++ builds, 100% Windows compatible.
    """
    def __init__(self, weights="weights/yolov8n.pt", device="cpu"):
        self.model = YOLO(weights)
        self.device = device

    def update(self, detections, frame):
        """
        Runs YOLOv8 tracking on the given frame.
        Returns track objects in unified format: {track_id, bbox, score}
        """
        results = self.model.track(
            source=frame,
            persist=True,
            tracker="botsort.yaml",
            device=self.device,
            stream=True
        )

        tracks = []
        for r in results:
            if not hasattr(r, "boxes"):
                continue
            for b in r.boxes:
                if b.id is None:
                    continue
                xyxy = b.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy.tolist()
                tracks.append({
                    "track_id": int(b.id.item()),
                    "bbox": [x1, y1, x2, y2],
                    "score": float(b.conf[0]) if hasattr(b, "conf") else 1.0
                })

        return tracks
