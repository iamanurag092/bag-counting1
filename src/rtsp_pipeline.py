# rtsp_pipeline.py
# Runs RTSPReader + detector + tracker + counter in a background thread and stores latest annotated JPEG.

import cv2
import numpy as np
import threading
import time
from rtsp_reader import RTSPReader
from detector_yolov8 import YOLOv8Detector
from tracker_bytetrack import ByteTrackWrapper
from counting_homography import PerspectiveCounter

class RTSPPipeline:
    def __init__(self, rtsp_url, detector_weights="weights/yolov8n.pt", device="cpu",
                 homography_path="H_inv.npy", zone_world=None, stream_fps=15,
                 min_track_length=5, debounce_frames=3, save_output=None):

        if zone_world is None:
            raise RuntimeError("zone_world required")

        self.reader = RTSPReader(rtsp_url)
        self.detector = YOLOv8Detector(weights=detector_weights, device=device)
        self.tracker = ByteTrackWrapper(weights=detector_weights, device=device)



        try:
            self.H_inv = np.load(homography_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load homography {homography_path}: {e}")

        self.counter = PerspectiveCounter(
            self.H_inv, zone_world,
            min_track_length=min_track_length,
            debounce_frames=debounce_frames
        )

        self._thread = None
        self._stop = threading.Event()
        self._frame_lock = threading.Lock()
        self._jpeg = None

        self.save_output = save_output
        self._writer = None

    def start(self):
        self.reader.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _init_writer(self, frame_shape, fps=15):
        if not self.save_output:
            return
        h, w = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(self.save_output, fourcc, fps, (w, h))

    def _loop(self):
        while not self._stop.is_set():
            frame = self.reader.read(timeout=1.0)
            if frame is None:
                time.sleep(0.02)
                continue

            try:
                if self._writer is None and self.save_output:
                    self._init_writer(frame.shape, fps=15)

                detections = self.detector.predict(frame)
                tracks = self.tracker.update(detections, frame)
                self.counter.update_tracks(tracks)

                annotated = frame.copy()
                for t in tracks:
                    tid = t["track_id"]
                    x1, y1, x2, y2 = t["bbox"]
                    cv2.rectangle(annotated, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(annotated, f"ID:{tid}", (x1, y1-6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                cv2.putText(annotated, f"Count: {self.counter.total_count}",
                            (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

                if self._writer is not None:
                    self._writer.write(annotated)

                ok, jpeg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self._frame_lock:
                        self._jpeg = jpeg.tobytes()

            except Exception as e:
                print("RTSPPipeline error:", e)
                time.sleep(0.05)

    def get_jpeg(self):
        with self._frame_lock:
            return self._jpeg

    def mjpeg_generator(self, boundary="frame"):
        while not self._stop.is_set():
            jpeg = self.get_jpeg()
            if jpeg:
                yield (
                    b"--%s\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" %
                    (boundary.encode(), len(jpeg))
                ) + jpeg + b"\r\n"
            else:
                time.sleep(0.05)

    def stop(self):
        self._stop.set()
        try:
            self.reader.stop()
        except:
            pass

        if self._thread:
            self._thread.join(timeout=1.0)

        if self._writer:
            try:
                self._writer.release()
            except:
                pass
