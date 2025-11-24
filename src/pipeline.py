# src/pipeline.py
import cv2
from detector_yolov8 import YOLOv8Detector
from tracker_bytetrack import ByteTrackWrapper
from counting_homography import PerspectiveCounter
import numpy as np
import os

def load_homography_from_file(path):
    # stored as npy 3x3
    if os.path.exists(path):
        return np.load(path)
    return None

def run_video_pipeline(video_path, out_path=None, detector_weights="yolov8n.pt", device="cpu",
                       bytetrack_fps=25, homography_path="H_inv.npy", zone_world=None):
    # initialize modules
    detector = YOLOv8Detector(weights=detector_weights, device=device)
    tracker = ByteTrackWrapper(weights=detector_weights, device=device)



    H_inv = load_homography_from_file(homography_path)
    if H_inv is None:
        raise RuntimeError("Homography inverse (image->world) matrix not found. Create and save H_inv.npy")
    if zone_world is None:
        raise RuntimeError("zone_world (polygon in world coords) must be provided")

    counter = PerspectiveCounter(H_inv, zone_world)

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or bytetrack_fps

    writer = None
    if out_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detections = detector.predict(frame)  # list of [x1,y1,x2,y2,conf,cls]
        tracks = tracker.update(detections, frame)  # list of {"track_id", "bbox", "score"}

        # counting
        new_counts = counter.update_tracks(tracks)

        # annotate frame
        for t in tracks:
            tid = t["track_id"]
            x1,y1,x2,y2 = t["bbox"]
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID:{tid}", (x1, max(10,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.putText(frame, f"Count: {counter.total_count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

        if writer:
            writer.write(frame)

        frame_idx += 1

    cap.release()
    if writer:
        writer.release()

    return counter.total_count
