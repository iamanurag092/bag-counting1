# compute_homography.py
import cv2
import numpy as np

# image_points: list of (x,y) pixel coords, world_points: list of (X,Y) world coords
def compute_and_save_homography(image_points, world_points, out_path="H_inv.npy"):
    img_pts = np.array(image_points, dtype=float)
    wrd_pts = np.array(world_points, dtype=float)
    H, status = cv2.findHomography(img_pts, wrd_pts, cv2.RANSAC, 5.0)
    if H is None:
        raise RuntimeError("Homography estimation failed")
    H_inv = H  # mapping image -> world
    np.save(out_path, H_inv)
    print("Saved homography to", out_path)

if __name__ == "__main__":
    # SAMPLE POINTS — YOU MUST EDIT THESE BASED ON YOUR CAMERA SETUP!
    # Image pixel coordinates (from captured frame)
    image_points = [
        [100, 400],
        [600, 400],
        [80, 800],
        [620, 800]
    ]

    # World coordinates (your measurement in meters/feet)
    world_points = [
        [0, 0],
        [10, 0],
        [0, 5],
        [10, 5]
    ]

    compute_and_save_homography(image_points, world_points, out_path="H_inv.npy")
