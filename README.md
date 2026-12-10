# Smart AI CCTV Attendance System & Monthly Excel Flusher

> **Project Submission:** Built and iteratively improved for the **Emergent Software Engineering (SWE) Internship Assessment**.

A production-ready, full-stack facial recognition attendance management system designed for CCTV camera streams and laptop webcam operation, featuring user authentication, student management database, real-time bounding box AI recognition, and automated 1-month attendance flushing with Excel percentage calculation.

---

## 📌 Problem Statement

Manual classroom attendance wastes lecture time, allows proxy attendance, and makes monthly compliance reporting slow and error-prone. Deploying an automated AI CCTV system on real campuses introduces four constraints: heavy deep-learning models overload low-cost servers, ephemeral cloud containers lose enrolled face datasets on restart, private LAN RTSP cameras cannot be reached directly from cloud hosts, and unbounded logs degrade database performance. To solve this, I built a lightweight OpenCV LBPH attendance platform with database-backed face hydration, dual SQLite/PostgreSQL support, a secure LAN CCTV gateway agent with browser webcam fallback, role-based access control, and an automated 30-day Excel attendance flusher.

---

## 🌟 Key Features

1. **User Authentication & Role Management:**
   - Secure sign-in for Administrators and Teachers with password hashing.
   - Pre-seeded default admin account (`admin` / `admin123`).

2. **Registered Student Database:**
   - Complete student directory (Roll Number, Full Name, Department, Year, Division).
   - Facial biometrics enrollment with camera snapshot capture or photo upload.
   - DeepFace ArcFace embeddings automatically generated and synchronized.

3. **Dual CCTV & Laptop Camera AI Stream:**
   - **CCTV Stream:** Real-time RTSP/HTTP IP camera stream processing via OpenCV.
   - **Laptop In-Browser Webcam:** Captures directly in the browser via HTML5 Canvas/WebRTC and performs AI recognition, enabling webcam usage even when running inside Docker!
   - Real-time bounding boxes (Green for recognized students, Red for Unknown).
   - Configurable anti-duplicate cooldown (default 60 seconds).

4. **1-Month Attendance Flusher & Excel Sheet:**
   - Calculates monthly student attendance like an Excel sheet using the formula:
     $$\text{Attendance \%} = \left(\frac{\text{Days Present}}{\text{Total Working Days}}\right) \times 100$$
   - Color-coded status badges: Good ($\ge 75\%$), Warning ($60-74.9\%$), Defaulter ($< 60\%$).
   - One-click styled Excel export (`.xlsx`) and CSV download.
   - **1-Month Flush:** Automated 30-day retention worker archives historical monthly percentage summaries and purges detailed raw logs older than 30 days.

5. **Ready for Both Laptop & Docker:**
   - One-click launcher `start_laptop.bat` for Windows laptops.
   - `Dockerfile` and `docker-compose.yml` for multi-platform containerized deployment.

---

## 🚀 Running on Your Laptop (Instant Start)

### Option 1: One-Click Windows Launcher
Simply double-click:
```bat
start_laptop.bat
```
*(Or run `powershell -ExecutionPolicy Bypass -File start_laptop.ps1` in PowerShell)*

This automatically detects your Python runtime, checks dependencies, launches the server on port `5000`, and opens `http://localhost:5000` in your default browser.

### Option 2: Manual Python Command
```powershell
cd app
python server.py
```
Open **`http://localhost:5000`** in your browser.

**Default Login Credentials:**
- **Username:** `admin`
- **Password:** `admin123`

---

## 🐳 Running with Docker

### Using Docker Compose:
```bash
docker compose up --build
```

### Using Docker CLI:
```bash
docker build -t smart-attendance:v1 .
docker run -d -p 5000:5000 \
  -v ./app/data:/app/data \
  -v ./app/dataset:/app/dataset \
  -v ./app/exports:/app/exports \
  --name smart-attendance-system smart-attendance:v1
```

Access the dashboard at **`http://localhost:5000`**.

---

## 📹 Configuring CCTV Camera

To connect an IP CCTV Camera:
1. Open the dashboard at `http://localhost:5000`.
2. Navigate to the **Settings** tab.
3. In **CCTV Stream URL**, enter your RTSP or HTTP camera stream URL, for example:
   - RTSP Stream: `rtsp://admin:password@192.168.1.100:554/stream1`
   - HTTP/MJPEG: `http://192.168.1.100:8080/video`
   - Laptop Webcam Index: `0`
4. Click **Save Settings** to switch the video feed immediately.

Alternatively, on the **Live Monitor** tab, click **"Laptop Webcam"** to stream and detect faces directly through your laptop's browser!

---

## 📊 Monthly Excel Report & 1-Month Flush Details

- **Excel Spreadsheet Export:** Click **"Export to Excel (.xlsx)"** on the Monthly Sheet tab. It generates a formatted Excel workbook with color-coded percentages and class average formulas.
- **1-Month Data Flush:** Click **"Flush Attendance (> 30 Days)"**. The system will:
  1. Calculate the full monthly summary for records older than 30 days.
  2. Permanently save student attendance percentages in the `monthly_reports` archive table.
  3. Export a permanent backup Excel sheet into `app/exports/`.
  4. Flush/purge raw timestamp records older than 30 days to optimize system performance.

---

## 📁 Project Structure

```
smart-attendance-v1/
│
├── Dockerfile                  # Container definition with pre-cached ArcFace weights
├── docker-compose.yml          # Container orchestration with volume mounts
├── start_laptop.bat            # One-click Windows laptop launcher
├── start_laptop.ps1            # One-click PowerShell launcher
├── README.md                   # System documentation
│
└── app/
    ├── server.py               # Flask REST API, video streaming, & background workers
    ├── database.py             # SQLite DB manager (users, students, attendance, archives)
    ├── face_engine.py          # ArcFace DeepFace & Haar Cascade face recognition engine
    ├── attendance_flusher.py   # Monthly percentage calculator, Excel generator, & 1-month flusher
    ├── requirements.txt        # Python dependency manifest
    │
    ├── templates/
    │   └── index.html          # Modern, responsive single-page dashboard UI
    │
    ├── data/
    │   └── smart_attendance.db # Persistent SQLite database
    ├── dataset/                # Enrolled student face biometrics
    └── exports/                # Generated monthly Excel spreadsheets (.xlsx)
```
