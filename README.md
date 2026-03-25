# 🧠 NeuralFace – Real-Time Face Recognition System

A real-time face recognition system built using **OpenCV + classical deep feature pipeline**, capable of identifying individuals from live webcam input without requiring GPU or deep learning frameworks.

---

## 🚀 Key Highlights

- 🔍 Real-time face recognition (CPU-based, ~3 FPS)
- 🧠 Custom feature engineering pipeline (~5600 → 128 dimensions)
- ⚡ Fast training (~0.1s for 50 identities)
- 🎯 High accuracy under controlled lighting conditions
- 📊 Attendance tracking + analytics dashboard

---

## 🖼 Demo

(Add screenshots or GIF here — VERY IMPORTANT)

---

## 🛠 Tech Stack

- Python  
- OpenCV  
- NumPy  
- Scikit-learn  
- SciPy  
- Flask (Backend API)  
- HTML, CSS, JavaScript (Frontend)  
- SQLite (Database)  

---

## ⚙️ How It Works

### Feature Pipeline

Face Image → Alignment → Feature Extraction → PCA → 128-D Embedding → Classification

### Feature Extraction Includes:
- HOG (edge & gradient features)
- Gabor filters (multi-scale texture)
- LBP (local texture patterns)
- Gradient statistics

### Model:
- PCA for dimensionality reduction
- SVM (RBF kernel) for classification
- Cosine similarity for verification

---

## 📋 Features

- Real-time face detection & recognition  
- Face alignment using eye detection  
- Identity registration (8–15 samples per user)  
- Model training with PCA + SVM  
- Attendance session tracking  
- Analytics dashboard with reports  
- CSV export functionality  

---

## 📂 Project Structure
facerec/
├── backend/
├── frontend/
└── data/

---

## 📊 Results

- Achieved reliable recognition in real-time conditions  
- Optimized for CPU-only systems  
- Fast training and inference performance  

*(You can improve this by adding actual accuracy % later)*

---

## ▶️ Installation

```bash
pip install flask opencv-python numpy scikit-learn scipy
python backend/app.py
Open: http://localhost:5000

Login: admin / admin123
👩‍💻 Author

Jawaria Sabir
BS Artificial Intelligence Student
Open to AI / ML Internships
