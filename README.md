
# 📦 Bag Counting System Using Computer Vision

A high-performance **Bag Counting System** built using **YOLO Object Detection** and **Tracking Algorithms** (SORT / ByteTracker).  
Supports **video files**, **webcams**, and **RTSP CCTV/IP camera streams** — fully tested in real-world environments.

---

## 🚀 Features

- Real-time YOLO-based detection  
- Multi-object tracking (SORT / ByteTracker)  
- **RTSP Stream Support (Tested)**  
- Unique ID assignment prevents double counting  
- Works with CCTV / IP Cameras / NVR  
- Saves output video  
- Optional CSV/JSON analytics  
- Homography calibration supported  

---

## 🛠️ Tech Stack

- Python 3.x  
- OpenCV  
- Ultralytics YOLO  
- SORT / ByteTracker  
- NumPy  
- (Optional) Flask dashboard  

---

## 📁 Project Structure

```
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
```

---

## 🔧 Installation

### 1. Clone Repository

```bash
git clone https://github.com/iamanurag092/bag-counting1.git
cd bag-counting1
```

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scriptsctivate      # Windows
source venv/bin/activate   # Linux/Mac
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## 1. Run on a Video File

```bash
python src/main.py --input input/sample_video.mp4 --output output/result.mp4
```

---

## 2. Run on Webcam

```bash
python src/main.py --cam 0
```

---

## 3. Run on RTSP Stream (Tested)

```bash
python src/main.py --rtsp "rtsp://username:password@192.168.1.10:554/stream"
```

### RTSP Testing Notes

- Tested with Hikvision, Dahua, Uniview, TP-Link, generic NVR  
- Handles typical RTSP delay (2–5 s)  
- Stable 20–30 FPS  
- Supports H.264 and H.265  
- Auto-reconnect based on implementation  

---

# 🧠 How It Works

### 1. YOLO Detection

Detects bags per frame with bounding boxes and confidence scores.

### 2. Tracking

ByteTracker/SORT assigns **unique IDs** to each detected bag.

### 3. Counting

Tracked IDs crossing a **virtual line** increment count.  
Homography improves accuracy for perspective-heavy scenes.

---

## 📈 Use Cases

- Retail checkout counters  
- Airport baggage movement  
- Warehouse bag/box flow  
- Factory conveyor analysis  
- Retail surveillance  

---

## ✨ Example Output

- **Total bags counted:** 27  
- **Output video stored in:** `/output`  
- **Processing speed:** 20–30 FPS (hardware dependent)  

---

## 📌 Future Enhancements

- [ ] Flask dashboard for web interface  
- [ ] Live analytics and reporting  
- [ ] Cloud deployment (AWS / Azure / Vultr)  
- [ ] Improved RTSP auto-reconnect functionality  
- [ ] WebRTC for low-latency streaming  

---

## 🤝 Contributing

Contributions, issues, and pull requests are welcome. Feel free to contribute and improve the system.

---

## 🧑‍💻 Author

**Anurag**  
GitHub: [@iamanurag092](https://github.com/iamanurag092)

---
