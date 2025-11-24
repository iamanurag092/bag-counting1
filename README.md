📦 Bag Counting System Using Computer Vision

A high-performance Bag Counting System built using YOLO Object Detection and Tracking Algorithms (SORT / ByteTracker).
Supports video files, webcams, and RTSP CCTV/IP camera streams — fully tested for real-world deployment.

🚀 Features

⚡ Real-time YOLO-based Bag Detection

🎯 Multi-object Tracking (SORT / ByteTracker)

📡 RTSP Stream Support (Tested in live environment)

🔁 Prevents Double Counting using Unique Track IDs

🎥 Works with CCTV, NVR, and IP Cameras

💾 Saves processed output as MP4

📊 Optional CSV/JSON analytics

📐 Homography calibration supported

🛠️ Tech Stack

Python 3.x

OpenCV

Ultralytics YOLO

SORT / ByteTracker

NumPy

Optional: Flask (Dashboard Integration)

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
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/Mac

3️⃣ Install Dependencies
pip install -r requirements.txt

▶️ Running the Project
🎞️ 1. Run on a Video File
python src/main.py --input input/sample_video.mp4 --output output/result.mp4

🎥 2. Run on Webcam
python src/main.py --cam 0

📡 3. Run on RTSP Stream (Tested & Stable)
python src/main.py --rtsp "rtsp://username:password@192.168.1.10:554/stream"

✔ RTSP Testing Notes

Works with Hikvision, Dahua, Uniview, TP-Link, Generic NVRs

Handles normal 2–5 sec RTSP delay

Stable at 20–30 FPS depending on hardware

Supports H.264 and H.265

Reconnect logic works depending on your setup

🧠 How It Works
🟥 1. YOLO Object Detection

Detects bags in each frame with bounding boxes + class confidence.

🟦 2. Tracking (SORT / ByteTracker)

Each detected bag receives a unique ID, enabling accurate counting.

🟩 3. Counting Logic

Objects crossing a defined virtual line/zone increment the count.
Homography calibration ensures consistent geometric evaluation.

📈 Use Cases

Retail checkout bag monitoring

Airport baggage flow tracking

Warehouse bag/box inventory movement

Factory production line analytics

Surveillance analytics for retail stores

✨ Example Output

Total Bags Counted: 27

Output Video: stored in /output

Performance: ~20–30 FPS (hardware dependent)

📌 Future Improvements

 Flask Web Dashboard

 Real-time graphs + analytics

 Cloud deployment (AWS / Azure / Vultr)

 Enhanced RTSP auto-reconnect

 WebRTC streaming

🤝 Contributing

Feel free to open issues or submit pull requests.

🧑‍💻 Author

Anurag
🔗 GitHub: @iamanurag092
