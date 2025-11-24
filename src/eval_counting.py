# src/eval_counting.py
"""
Simple evaluator: compare ground-truth single-number counts with prediction.
For better evaluation you should provide per-video GT and per-frame GT events.
"""
import argparse
import json
from pipeline import run_video_pipeline

def evaluate(video, gt_count, **kwargs):
    pred = run_video_pipeline(video, **kwargs)
    error = abs(pred - int(gt_count))
    pct_error = error / max(1, int(gt_count)) * 100.0
    print(f"GT: {gt_count}, Pred: {pred}, AbsError: {error}, PercentError: {pct_error:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--gt", required=True, help="ground truth integer count")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--homography", default="H_inv.npy")
    args = parser.parse_args()
    evaluate(args.video, args.gt, detector_weights=args.weights, homography_path=args.homography, zone_world=[(0,0),(10,0),(10,5),(0,5)])
