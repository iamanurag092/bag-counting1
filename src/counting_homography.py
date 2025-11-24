# src/counting_homography.py
"""
Perspective-aware counting using homography.
- Use cv2.findHomography with a set of image points -> world-plane points (bird's eye)
- Count when track centroid crosses into a polygonal zone in world coords
"""
import numpy as np
from collections import defaultdict

def point_in_poly(pt, poly):
    # ray-casting algorithm
    x, y = pt
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside

class PerspectiveCounter:
    def __init__(self, H_inv, zone_world_poly, min_track_length=5, debounce_frames=3):
        """
        H_inv: 3x3 homography matrix mapping image -> world (image_to_world)
        zone_world_poly: list of (x,y) points in world coords defining counting zone
        min_track_length: minimum number of frames a track must exist to be eligible
        debounce_frames: require crossing to persist for this many frames
        """
        self.H_inv = H_inv
        self.zone = zone_world_poly
        self.min_track_length = min_track_length
        self.debounce_frames = debounce_frames

        self.track_history = defaultdict(list)   # track_id -> list of world centroids
        self.track_cross_state = {}              # track_id -> {"last_in":bool, "counter":int}
        self.total_count = 0

    def image_to_world(self, x, y):
        p = np.array([x, y, 1.0])
        wp = self.H_inv.dot(p)
        wp = wp / (wp[2] + 1e-9)
        return (float(wp[0]), float(wp[1]))

    def update_tracks(self, tracks):
        """
        tracks: iterable of dicts with {"track_id", "bbox": [x1,y1,x2,y2]}
        returns: newly counted track_ids (list)
        """
        new_counts = []
        for t in tracks:
            tid = int(t["track_id"])
            x1,y1,x2,y2 = t["bbox"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            world_pt = self.image_to_world(cx, cy)
            hist = self.track_history[tid]
            hist.append(world_pt)
            if len(hist) > 30:
                hist.pop(0)

            if len(hist) < self.min_track_length:
                continue

            prev = hist[-2]
            cur = hist[-1]
            prev_in = point_in_poly(prev, self.zone)
            cur_in = point_in_poly(cur, self.zone)

            # initialize debounce state
            state = self.track_cross_state.get(tid, {"last_in": prev_in, "counter": 0})
            if (not state["last_in"]) and cur_in:
                # candidate entering
                state["counter"] += 1
                if state["counter"] >= self.debounce_frames:
                    # commit count
                    self.total_count += 1
                    new_counts.append(tid)
                    state["counter"] = 0
                    state["last_in"] = True
            elif state["last_in"] and (not cur_in):
                # left zone
                state["last_in"] = False
                state["counter"] = 0
            else:
                # stable inside or outside
                state["counter"] = 0
                state["last_in"] = cur_in

            self.track_cross_state[tid] = state

        return new_counts
