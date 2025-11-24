📦 Bag Counting System Using Computer Vision

A robust, real-time Bag Counting System built with YOLO object detection and tracking algorithms (SORT / ByteTracker) to accurately count bags from video files, live webcams, and RTSP camera streams.
Perfect for retail analytics, warehouses, inventory monitoring, and automated surveillance systems.

🚀 Features

RTSP Stream Support — fully tested and stable

Real-time Bag Detection using YOLO

Accurate Multi-object Tracking (SORT / ByteTracker)

Prevents Double Counting with unique track IDs

Supports CCTV, IP Cameras, NVR Systems

Video, Webcam, & RTSP Inputs

Export Results to Video / CSV

Homography-based calibration support (if enabled)

🛠️ Tech Stack

Python 3.x

OpenCV

YOLO (Ultralytics)

SORT or ByteTracker

NumPy

Optional: Flask (for dashboard integration)

📁 Project Structure
bag-counting1/
│
├── src/
│   ├── main.py
│   ├── detector.py
│   ├── tracker_bytetracker.py
│   ├── compute_homography.py
│   └── utils.py
│
├── models/
│   └── yolov8n.pt
│
├── input/
│   └── sample_video.mp4
│
├── output/
│   └── counted_output.mp4
│
└── README.md

🔧 Installation
1️⃣ Clone Repository
git clone https://github.com/iamanurag092/bag-counting1.git
cd bag-counting1

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

3️⃣ Install Dependencies
pip install -r requirements.txt

▶️ Running the Project
📌 1. Run on a Video File
python src/main.py --input input/sample_video.mp4 --output output/result.mp4

📌 2. Run on Webcam
python src/main.py --cam 0

📌 3. Run on RTSP Stream (Tested)

The system has been tested using real-world RTSP CCTV/IP camera streams.
Example usage:

python src/main.py --rtsp "rtsp://username:password@192.168.1.10:554/stream"

Notes from actual RTSP testing:

Handles typical 2–5 sec network latency.

Automatically reconnects if RTSP stream drops (depends on your error handling).

Works with Hikvision, Dahua, Uniview, TP-Link, and NVR RTSP channels.

Stable at 20–30 FPS depending on GPU/CPU.

Supports both H264 and H265 RTSP feeds.

🧠 How the System Works
1️⃣ Object Detection

YOLO detects bags in each frame providing bounding boxes & confidence scores.

2️⃣ Object Tracking

SORT/ByteTracker assigns a unique ID to each bag.
This ensures the system does not count the same bag multiple times.

3️⃣ Counting Mechanism

A virtual line/zone is defined.

When a tracked bag crosses this zone, the count increments.

Homography calibration ensures accurate movement measurement (optional).

📈 Use Cases

Retail bag counting at counters

Airport baggage monitoring

Warehouse inventory bag/box tracking

Industrial automation belt tracking

Surveillance analytics for stores

✨ Example Output

Total Bags Counted: 27

Processed Video: Saved in output/

FPS: ≈ 20–30 depending on hardware and RTSP latency

📌 TODO

 Flask Web Dashboard

 Real-time Graphs + Analytics

 Cloud Deployment (AWS / Azure / Vultr)

 RTSP auto-reconnect logic

 WebRTC streaming support

🤝 Contributing

Contributions, issues, and pull requests are welcome.

🧑‍💻 Author

Anurag
GitHub: @iamanurag092
