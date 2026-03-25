# 🧠 NeuralFace – Deep Learning Face Recognition System

Real-time face recognition using **OpenCV + scikit-learn deep feature pipeline**.  
**Zero deep-learning framework required** — runs entirely on CPU with just `flask`, `opencv-python`, `numpy`, `scikit-learn`, and `scipy`.

---

## 🚀 Quick Start

```bash
# Install dependencies (only 5 packages)
pip install flask opencv-python numpy scikit-learn scipy

# Start the server
python backend/app.py
```

Open **http://localhost:5000** and login with **admin / admin123**

---

## 🔬 How It Works

### Deep Feature Pipeline (FaceNet-style)

```
Face Image → Alignment → Feature Extraction → PCA Compression → 128-D Embedding
                               ↓
           ┌─────────────────────────────────────┐
           │  Multi-scale HOG  (spatial gradients) │
           │  Gabor Filter Bank (6 orient × 4 freq)│  ≈ 5,600 dims
           │  LBP Histograms   (local texture)     │
           │  Gradient Statistics (per-grid)       │
           └─────────────────────────────────────┘
                               ↓
           PCA → L2-normalised 128-D embedding
                               ↓
              SVM (RBF kernel) + Cosine similarity
              → Fused identification score
```

### Why This Works
- **HOG** captures edge/gradient structure — same person looks similar under varying lighting
- **Gabor filters** capture frequency-selective texture at multiple scales and orientations
- **LBP** encodes micro-texture patterns robust to monotonic illumination changes
- **PCA** projects to maximally-discriminative subspace (like a learned face space)
- **SVM + cosine fusion** — SVM handles nonlinear class boundaries; cosine catches template similarity

---

## 📋 Features

| Feature | Details |
|---|---|
| **Live Recognition** | Webcam feed, 3 fps, real-time annotation |
| **Face Alignment** | Eye-detection + geometric correction |
| **Registration** | Capture 8–15 samples per identity |
| **Model Training** | PCA + SVM, ~0.1s for 50 identities |
| **Verification** | 1:1 face comparison with cosine distance |
| **Sessions** | Log attendance by session |
| **Analytics** | History, date-range reports, CSV export |
| **Gallery** | Browse all enrolled identities |

---

## 🗂 Structure

```
facerec/
├── backend/
│   ├── app.py         ← Flask API (17 routes)
│   ├── detector.py    ← Face detection + alignment
│   ├── embedder.py    ← Deep features + PCA + SVM
│   └── database.py    ← SQLite3 data layer
├── frontend/
│   ├── index.html
│   ├── css/style.css  ← Neural-net Orbitron/Rajdhani theme
│   └── js/app.js      ← Full SPA logic
└── data/
    ├── db/            ← SQLite database (auto-created)
    └── models/        ← face model .pkl (auto-saved)
```

---

## 🛠 Troubleshooting

**Port 5000 taken (macOS):** Change `port=5000` to `port=5001` in `backend/app.py`

**"Need ≥ 2 identities to train":** Register at least 2 different people before training

**Low accuracy tips:**
- Capture 12+ samples per person
- Use consistent lighting (avoid strong backlight)
- Vary head angle slightly during capture
- Re-train after adding new identities
