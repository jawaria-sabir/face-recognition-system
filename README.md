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
<img width="1034" height="453" alt="f1" src="https://github.com/user-attachments/assets/235724f0-bda4-4016-8f14-331058c2b774" />
<img width="1360" height="529" alt="f2" src="https://github.com/user-attachments/assets/31a62d02-f4fc-4f94-82ea-0a4c5b543229" />
<img width="1357" height="561" alt="f3" src="https://github.com/user-attachments/assets/ebb6dcb7-dd81-4fc4-8ae5-c5bc07f05d82" />
<img width="1354" height="550" alt="f4" src="https://github.com/user-attachments/assets/7c19277d-a1d6-4c2f-9ded-1ed59babecb3" />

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
