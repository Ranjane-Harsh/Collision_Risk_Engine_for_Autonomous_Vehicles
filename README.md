# Collision Risk Engine

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.4 + CUDA](https://img.shields.io/badge/PyTorch-2.4%2BCUDA-EE4C2C.svg)](https://pytorch.org/)
[![YOLO11x-seg](https://img.shields.io/badge/Perception-YOLO11x--seg-00B4D8.svg)](https://github.com/ultralytics/ultralytics)
[![Metric3D v2](https://img.shields.io/badge/Depth-Metric3D%20v2-FFB703.svg)](https://github.com/YvanYin/Metric3D)
[![nuScenes](https://img.shields.io/badge/Dataset-nuScenes%20v1.0--mini-8338EC.svg)](https://www.nuscenes.org/)
[![ISO 15623](https://img.shields.io/badge/Safety-ISO%2015623%20TTC-2EC4B6.svg)](https://www.iso.org/)
[![Gemini API (Google AI Studio)](https://img.shields.io/badge/VLM-Gemini%20API%20%28Google%20AI%20Studio%29-4285F4.svg)](https://aistudio.google.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%204D-FF4B4B.svg)](https://streamlit.io/)

> **A camera-only 3D safety engine that watches normal dashcam video, measures exact distances to cars and pedestrians in meters, predicts imminent crashes in seconds, and uses AI to explain critical road hazards.**

---
## 🧰 Tech Stack
**Python** • **PyTorch (FP16 CUDA)** • **Ultralytics YOLO11x-seg & ByteTrack** • **Metric3D v2** • **nuScenes DevKit** • **SciPy (Hungarian Matching)** • **OpenCV** • **Pydantic** • **Gemini API (Google AI Studio)** • **Streamlit** • **Plotly**

## 💡 What Does This Project Do? (In Simple Words)

Self-driving cars usually rely on roof-mounted **LiDAR laser scanners** that cost tens of thousands of dollars to know how far away obstacles are.

**Collision Risk Engine** solves this using **only a single front-facing camera**:
1. **Spots every road user** (cars, pedestrians, cyclists, buses, trucks) and traces their exact pixel outline.
2. **Estimates real-world distance in meters** for every pixel using camera lens calibration and deep metric depth estimation.
3. **Projects objects into 3D space** so it knows which obstacles are directly in the car's driving lane vs. safely parked or driving in an adjacent lane.
4. **Tracks approach speed over time** and computes **Time-To-Collision (TTC)**—flagging `CRITICAL` alerts when an impact is less than **1.5 seconds** away.
5. **Explains emergencies with Vision-Language AI**: Whenever a `CRITICAL` threat occurs, it sends the camera image + 3D telemetry to the **Gemini API** (via **Google AI Studio**) to summarize the danger (e.g., brake lights, pedestrian movement, recommended braking action).
6. **Grades itself against real LiDAR**: Compares its camera-only 3D estimates directly against nuScenes LiDAR ground truth to measure real accuracy and safety recall.

---

## 🔄 How It Works — Step by Step

```text
  Front Camera Video (nuScenes / Dashcam MP4 / Image Sequence)
         │
         ├──► [1. Detect & Track]     YOLO11x-seg + ByteTrack
         │                            Finds cars/pedestrians & keeps persistent IDs across frames
         │
         ├──► [2. Measure 3D Depth]   Metric3D v2 (with calibrated camera focal length)
         │                            Predicts per-pixel distance in meters + confidence map
         │
         ├──► [3. Lift into 3D Space] Pinhole Back-Projection (X, Y, Z) + Two-Zone Corridor
         │                            Checks if obstacle is in Primary Lane (±1.6m) or Cut-In Zone (±3.5m)
         │
         ├──► [4. Predict Crash Risk] 3D OLS Velocity Tracker + ISO 15623 TTC Engine
         │                            Calculates closing speed & Time-To-Collision -> CRITICAL / WARNING / SAFE
         │
         ├──► [5. AI Safety Analyst]  Event-Driven Gemini API via Google AI Studio (CRITICAL frames only)
         │                            Inspects image + 3D telemetry -> outputs structured action JSON
         │
         └──► [6. Export, Verify & Inspect]
                ├── Saves clean per-frame JSON, annotated frames, mask PNGs & depth NPYs
                ├── Benchmarks 3D accuracy & alert recall vs. nuScenes LiDAR ground truth
                └── Launches interactive 4D Streamlit Dashboard with 2D Bird's-Eye-View Radar
```

---

## 🚀 Key Engineering Highlights

* **Memory-Safe Two-Pass GPU Pipeline (Fits Inside 4 GB VRAM):** Runs heavy foundation models (`YOLO11x-seg` + `Metric3D v2`) sequentially in FP16—freeing CUDA memory between passes so Extra-Large models run reliably on a laptop **NVIDIA GTX 1650 (4 GB VRAM)** without out-of-memory crashes.
* **True Calibrated 3D Geometry (No 2D Guesswork):** Replaces brittle 2D screen-space trapezoids with calibrated pinhole back-projection ($K^{-1}$) and a **Two-Zone 3D Metric Corridor**:
  * **Primary Driving Lane (`±1.6 m`, up to `35 m` ahead):** Evaluates `PRIMARY_IMMEDIATE` (`≤ 5.0 m` bumper zone) and `PRIMARY_HORIZON` (`5.0–35.0 m` TTC horizon).
  * **Lateral Cut-In / Turn Zone (`1.6 m` to `3.5 m`):** Flags adjacent vehicles *only* if they are actively merging into the lane (`Time-To-Lane-Entry ≤ 2.5 s`), eliminating false alarms on parked or parallel cars.
* **Noise-Resilient Kinematics & ISO Safety Physics:** Smooths monocular depth jitter via closed-form **Ordinary Least Squares (OLS)** regression over rolling 3D trajectories and implements **ISO 15623 Time-To-Collision (TTC)** with division-by-zero and receding-target singularity guards.
* **Confidence-Gated Depth Extraction:** Filters out low-confidence depth edges and boundary "flying pixels" using epistemic spatial-gradient confidence gating and 10th–90th percentile truncation.
* **Event-Driven Multimodal VLM Reasoning:** Calls the **Gemini API** (via **Google AI Studio**) *only* on `CRITICAL` frames (with threat-ID cooldown debouncing and deterministic offline fallback), saving API cost and latency during safe driving.

---

## 📊 Ground-Truth Evaluation Framework (Pillars 1 & 3)

Unlike demo-only vision scripts, **Collision Risk Engine** includes an automated evaluation engine (`src/evaluation/evaluate.py`) using **3D Hungarian bipartite matching** (`scipy.optimize.linear_sum_assignment`) against **nuScenes LiDAR** ground truth:

| Pillar | Metric | What It Measures | Automotive Target |
| :--- | :--- | :--- | :--- |
| **Pillar 1: 3D Localization** | **mATE (meters)** | Mean 3D Euclidean distance error vs. LiDAR box centers | `< 0.80 m` |
| **Pillar 1: 3D Localization** | **MAE Longitudinal (`\|Z\|`) / Lateral (`\|X\|`)** | Isolates forward depth accuracy vs. lateral lane alignment | Minimized |
| **Pillar 1: Metric Depth** | **Dense LiDAR `AbsRel` & `RMSE`** | Per-pixel predicted depth error vs. projected `LIDAR_TOP` points | `AbsRel < 0.120` |
| **Pillar 3: Safety Reliability** | **Critical Warning Recall (%)** | % of true LiDAR hazards (`Z ≤ 5m` or `TTC ≤ 1.5s`) caught | `> 90.0%` |
| **Pillar 3: Safety Reliability** | **False Alarm Rate (FAR %)** | % of safe frames wrongly flagged as `CRITICAL` | `< 5.0%` |
| **Pillar 3: Safety Reliability** | **Mean Alert Lead Time (s)** | Average early warning margin before closest hazard peak | Maximized |

Run `python main.py --source nuscenes --evaluate` to generate `dataset_output/evaluation_report.json` and view the live benchmark table in both the terminal and dashboard.

---

## 🖥️ Interactive 4D Streamlit Dashboard

Launch `streamlit run dashboard/app.py` to explore processed driving sequences across 4 interactive tabs:
1. **4-Modality Frame Viewer:** Synchronized view of the Risk-Annotated 3D Corridor frame, TURBO Metric Depth map, Composite Segmentation Mask PNG, and Raw Camera frame—plus the Gemini VLM Hazard Panel.
2. **Interactive 2D Bird's-Eye-View (BEV) Radar:** Top-down Plotly radar plotting the ego car, `±1.6 m` primary lane, `±3.5 m` cut-in zone, and every obstacle at true metric $(X, Z)$ coordinates with hover kinematics.
3. **Kinematics & TTC Timeline:** Sequence-wide minimum TTC risk curve with `1.5s` CRITICAL and `2.5s` WARNING thresholds plus full per-object tables.
4. **Evaluation Report Tab:** Displays Pillar 1 and Pillar 3 LiDAR benchmark scores from `evaluation_report.json`.

---

## 📂 Project Structure

```text
Collision-Risk-Engine/
├── config/
│   └── config.yaml                     # Centralized thresholds, models, corridor & storage config
├── dashboard/
│   └── app.py                          # Production 4D Streamlit inspection & BEV radar app
├── src/
│   ├── dataset/
│   │   └── nuscenes_loader.py          # Calibrated nuScenes & raw folder loader with K scaling
│   ├── perception/
│   │   └── detector.py                 # YOLO11x-seg + ByteTrack FP16 instance segmentation wrapper
│   ├── depth/
│   │   ├── metric_depth_estimator.py   # Metric3D v2 canonical depth estimator + confidence maps
│   │   └── depth_utils.py              # Halo/flying-pixel rejection & TURBO depth colorizer
│   ├── geometry/
│   │   ├── unprojector.py              # Vectorized 2D -> 3D pinhole back-projection (X, Y, Z)
│   │   └── corridor.py                 # Two-Zone 3D Metric Corridor & ground-plane reprojection
│   ├── dynamics/
│   │   └── tracker_3d.py               # Rolling 3D trajectory buffer & OLS velocity estimator
│   ├── risk/
│   │   └── collision_engine.py         # ISO 15623 TTC engine & lateral TTLE cut-in detector
│   ├── cognitive/
│   │   └── vlm_reasoner.py             # Event-driven Gemini API (Google AI Studio) VLM with Pydantic schemas
│   ├── storage/
│   │   └── exporter.py                 # 5-modality exporter (RGB, Annotated, Mask PNG, Depth NPY, JSON)
│   ├── evaluation/
│   │   └── evaluate.py                 # Pillars 1 & 3 evaluator vs. nuScenes LiDAR ground truth
│   └── utils/
│       └── visualizer.py               # 3D corridor overlay, risk badges, HUD & BEV radar inset
├── main.py                             # End-to-end Two-Pass / Single-Pass CLI pipeline
├── requirements.txt                    # Project dependencies
├── test_phase7.py                      # Unit tests for LiDAR evaluation & Hungarian matching
└── test_phase8.py                      # End-to-end pipeline & dashboard integration tests
```

---

## 🛠️ Quickstart Guide

### 1. Environment Setup
Create/activate a Python 3.10+ environment with PyTorch CUDA and install dependencies:
```bash
pip install -r requirements.txt
pip install mmengine   # Required to load Metric3D v2 via torch.hub
```

### 2. Dataset Setup (`nuScenes v1.0-mini`)
Download `v1.0-mini.tgz` from [nuScenes](https://www.nuscenes.org/nuscenes) and extract it to `data/nuscenes/`:
```text
data/nuscenes/
├── maps/
├── samples/   (CAM_FRONT, LIDAR_TOP, ...)
├── sweeps/
└── v1.0-mini/
```

### 3. Run the 4D Pipeline
* **Calibrated nuScenes Scene + Ground-Truth LiDAR Evaluation:**
  ```bash
  python main.py --source nuscenes --scene-idx 0 --evaluate
  ```
* **Quick 15-Frame Test on nuScenes:**
  ```bash
  python main.py --source nuscenes --scene-idx 0 --max-frames 15 --evaluate
  ```
* **Run on Any Image Folder or MP4 Dashcam Video:**
  ```bash
  python main.py --source path/to/dashcam_video.mp4 --frame-skip 3 --max-frames 100
  ```
* *(Optional)* Enable live **Gemini API** reasoning on `CRITICAL` frames (generate your key via [Google AI Studio](https://aistudio.google.com/)):
  ```powershell
  $env:GEMINI_API_KEY="your_api_key_here"
  ```

### 4. Launch the 4D Dashboard
```bash
streamlit run dashboard/app.py
```

### 5. Run Automated Verification Tests
```bash
python test_phase7.py
python test_phase8.py
```

---


