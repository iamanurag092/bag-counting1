# src/rtsp_reader.py
"""
Threaded RTSP frame reader with automatic reconnect and simple frame skipping.
Usage:
    reader = RTSPReader(rtsp_url, width=1280, height=720)
    reader.start()
    frame = reader.read()  # latest frame (or None)
    reader.stop()
"""
import cv2
import threading
import time

class RTSPReader:
    def __init__(self, rtsp_url, width=None, height=None, reconnect_delay=5.0, max_queue=1):
        self.url = rtsp_url
        self.width = width
        self.height = height
        self.reconnect_delay = reconnect_delay
        self.max_queue = max_queue

        self.capture = None
        self._stopped = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._frame = None
        self._last_read_time = 0.0

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stopped.clear()
        self._thread = threading.Thread(target=self._run, name="rtsp-reader-thread", daemon=True)
        self._thread.start()

    def _open_capture(self):
        if self.capture:
            try:
                self.capture.release()
            except Exception:
                pass
            self.capture = None
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
        # try to read once to validate
        for i in range(5):
            ok, _ = cap.read()
            if ok:
                return cap
            time.sleep(0.2)
        cap.release()
        return None

    def _run(self):
        while not self._stopped.is_set():
            try:
                if not self.capture or not self.capture.isOpened():
                    self.capture = self._open_capture()
                    if not self.capture:
                        # failed to open - wait then retry
                        time.sleep(self.reconnect_delay)
                        continue

                ok, frame = self.capture.read()
                if not ok or frame is None:
                    # stream broken — attempt reconnect
                    try:
                        self.capture.release()
                    except Exception:
                        pass
                    self.capture = None
                    time.sleep(self.reconnect_delay)
                    continue

                # store only the latest frame (simple queue of size 1)
                with self._lock:
                    self._frame = frame
                    self._last_read_time = time.time()

            except Exception as e:
                # log minimal error then sleep and retry
                print("RTSPReader loop error:", str(e))
                time.sleep(self.reconnect_delay)

    def read(self, timeout=0.5):
        """
        Return the latest frame (BGR) or None if not available.
        timeout: optional staleness threshold in seconds (return None if last frame older than this)
        """
        with self._lock:
            frame = self._frame.copy() if self._frame is not None else None
            last = self._last_read_time
        if frame is None:
            return None
        if timeout is not None and (time.time() - last) > timeout:
            return None
        return frame

    def stop(self):
        self._stopped.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        try:
            if self.capture:
                self.capture.release()
        except Exception:
            pass
        self.capture = None
