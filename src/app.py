# src/app.py
from flask import Flask, request, jsonify, Response
import os
from rtsp_pipeline import RTSPPipeline
import threading

app = Flask(__name__)

# keep a small registry of pipelines keyed by client-supplied id
PIPELINES = {}

@app.route("/")
def index():
    return "YOLOv8 + ByteTrack RTSP demo. POST /start-stream with JSON {id, rtsp_url} to begin."

@app.route("/start-stream", methods=["POST"])
def start_stream():
    payload = request.get_json(force=True)
    if not payload or "id" not in payload or "rtsp_url" not in payload:
        return jsonify({"error": "provide 'id' and 'rtsp_url' in JSON body"}), 400
    sid = payload["id"]
    rtsp_url = payload["rtsp_url"]
    weights = payload.get("weights", "yolov8n.pt")
    homography = payload.get("homography", "H_inv.npy")
    zone_world = payload.get("zone_world", None)
    if zone_world is None:
        return jsonify({"error": "zone_world polygon (list of [x,y]) must be provided"}), 400
    if sid in PIPELINES:
        return jsonify({"error": f"stream with id {sid} already running"}), 400

    pipeline = RTSPPipeline(rtsp_url, detector_weights=weights, homography_path=homography, zone_world=zone_world, device="cpu", stream_fps=15)
    pipeline.start()
    PIPELINES[sid] = pipeline
    return jsonify({"status": "started", "id": sid})

@app.route("/stop-stream", methods=["POST"])
def stop_stream():
    payload = request.get_json(force=True)
    sid = payload.get("id")
    if not sid or sid not in PIPELINES:
        return jsonify({"error": "invalid id"}), 400
    pipeline = PIPELINES.pop(sid)
    pipeline.stop()
    return jsonify({"status": "stopped", "id": sid})

@app.route("/stream/<sid>")
def stream(sid):
    """
    Live MJPEG stream for the active pipeline with id sid.
    """
    pipeline = PIPELINES.get(sid)
    if not pipeline:
        return jsonify({"error": "stream id not found"}), 404
    return Response(pipeline.mjpeg_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/count/<sid>")
def get_count(sid):
    pipeline = PIPELINES.get(sid)
    if not pipeline:
        return jsonify({"error": "stream id not found"}), 404
    return jsonify({"count": pipeline.counter.total_count})

if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
