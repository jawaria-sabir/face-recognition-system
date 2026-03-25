"""
embedder.py  –  Deep Face Embedding Engine
Architecture:
  • Multi-scale HOG descriptors  (spatial gradient statistics)
  • Gabor filter bank            (frequency/orientation texture)
  • LBP histograms               (local texture patterns)
  • SIFT-inspired patch statistics
  Combined → PCA → L2-normalised 128-D embedding (like FaceNet style)
  SVM + cosine-distance classifier for identification
  No PyTorch / TensorFlow / opencv-contrib required.
"""
import cv2
import numpy as np
import pickle
import os
import threading
import time
from datetime import datetime
from sklearn.svm import SVC
from sklearn.preprocessing import normalize, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from scipy.spatial.distance import cosine as cosine_dist

FACE_SIZE   = (96, 96)
EMBED_DIM   = 128    # final embedding size after PCA
MODEL_DIR   = os.path.join(os.path.dirname(__file__), "..", "data", "models")
MODEL_PATH  = os.path.join(MODEL_DIR, "facerec.pkl")

# ── Low-level feature extractors ──────────────────────────────────────────────

def _hog_features(gray, win=(64, 64)):
    """Multi-scale HOG descriptor."""
    resized = cv2.resize(gray, win)
    desc = cv2.HOGDescriptor(win, (16, 16), (8, 8), (8, 8), 9)
    return desc.compute(resized).flatten()


def _gabor_features(gray, freqs=(0.08, 0.16, 0.28, 0.45), n_orient=6, grid=(6, 6)):
    """Gabor filter bank → grid statistics (mean, std per cell)."""
    out = []
    h, w = gray.shape
    ch, cw = h // grid[0], w // grid[1]
    fgray = gray.astype(np.float32)

    for freq in freqs:
        for theta in np.linspace(0, np.pi, n_orient, endpoint=False):
            kern = cv2.getGaborKernel(
                (15, 15), sigma=3.5, theta=theta,
                lambd=1.0 / max(freq, 1e-6),
                gamma=0.5, psi=0, ktype=cv2.CV_32F
            )
            resp = cv2.filter2D(fgray, -1, kern)
            for gy in range(grid[0]):
                for gx in range(grid[1]):
                    cell = resp[gy*ch:(gy+1)*ch, gx*cw:(gx+1)*cw]
                    out.extend([float(cell.mean()), float(cell.std())])
    return np.array(out, dtype=np.float32)


def _lbp_features(gray, grid=(8, 8)):
    """LBP histogram with grid cells."""
    h, w = gray.shape
    lbp   = np.zeros_like(gray, dtype=np.uint8)
    OFFSETS = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c    = int(gray[y, x])
            code = 0
            for i, (dy, dx) in enumerate(OFFSETS):
                if int(gray[y+dy, x+dx]) >= c:
                    code |= (1 << i)
            lbp[y, x] = code

    ch, cw = h // grid[0], w // grid[1]
    hist   = []
    for gy in range(grid[0]):
        for gx in range(grid[1]):
            cell = lbp[gy*ch:(gy+1)*ch, gx*cw:(gx+1)*cw]
            h_, _ = np.histogram(cell.ravel(), bins=32, range=(0, 256))
            hist.extend(h_)
    return np.array(hist, dtype=np.float32)


def _gradient_stats(gray, grid=(4, 4)):
    """Gradient magnitude/orientation statistics per grid cell."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy)
    h, w = gray.shape
    ch, cw = h // grid[0], w // grid[1]
    out = []
    for gy_ in range(grid[0]):
        for gx_ in range(grid[1]):
            m = mag[gy_*ch:(gy_+1)*ch, gx_*cw:(gx_+1)*cw]
            a = ang[gy_*ch:(gy_+1)*ch, gx_*cw:(gx_+1)*cw]
            out.extend([m.mean(), m.std(), a.mean(), a.std()])
    return np.array(out, dtype=np.float32)


def extract_raw_features(gray_face):
    """
    Extract raw high-dimensional features from a pre-aligned grayscale face.
    ~3500-dim vector.
    """
    img = cv2.resize(gray_face, FACE_SIZE)
    eq  = cv2.equalizeHist(img)

    hog  = _hog_features(eq)
    gab  = _gabor_features(eq)
    lbp  = _lbp_features(eq)
    grad = _gradient_stats(eq)

    raw  = np.concatenate([hog, gab, lbp, grad]).astype(np.float32)
    n    = np.linalg.norm(raw)
    return raw / (n + 1e-8)


# ── FaceRecognizer ─────────────────────────────────────────────────────────────

class FaceRecognizer:
    """
    Deep face recognition via:
      raw features → PCA compression → L2 normalisation → SVM/cosine classifier
    Supports: register, update, delete, identify, verify
    """

    def __init__(self):
        self._lock        = threading.Lock()
        # Raw enrollment data
        self._raw_X: list     = []   # feature vectors
        self._raw_y: list     = []   # identity names
        # Fitted models
        self._pca:  PCA | None          = None
        self._clf:  SVC | None          = None
        self._le:   LabelEncoder | None = None
        # Per-identity template (mean embedding for cosine matching)
        self._templates: dict           = {}   # name → mean embed
        # Metadata
        self._meta: dict                = {}   # name → {count, registered_at, verified_count}
        # State
        self._trained    = False
        self._n_components = EMBED_DIM

        os.makedirs(MODEL_DIR, exist_ok=True)
        self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    state = pickle.load(f)
                self._raw_X     = state.get("raw_X", [])
                self._raw_y     = state.get("raw_y", [])
                self._pca       = state.get("pca")
                self._clf       = state.get("clf")
                self._le        = state.get("le")
                self._templates = state.get("templates", {})
                self._meta      = state.get("meta", {})
                self._trained   = self._clf is not None
                n = len(set(self._raw_y))
                print(f"[FaceRec] Loaded: {len(self._raw_X)} samples, {n} identities")
            except Exception as e:
                print(f"[FaceRec] Load failed: {e}")

    def save(self):
        with self._lock:
            with open(MODEL_PATH, "wb") as f:
                pickle.dump({
                    "raw_X":     self._raw_X,
                    "raw_y":     self._raw_y,
                    "pca":       self._pca,
                    "clf":       self._clf,
                    "le":        self._le,
                    "templates": self._templates,
                    "meta":      self._meta,
                }, f)

    # ── Registration ─────────────────────────────────────────────────────────

    def register(self, name: str, gray_face) -> dict:
        """Add one face sample for `name`. Returns sample count."""
        feat = extract_raw_features(gray_face)
        with self._lock:
            self._raw_X.append(feat)
            self._raw_y.append(name)
            if name not in self._meta:
                self._meta[name] = {
                    "registered_at":  datetime.now().isoformat(),
                    "sample_count":   0,
                    "verified_count": 0,
                }
            self._meta[name]["sample_count"] = self._raw_y.count(name)
        return {"name": name, "sample_count": self._meta[name]["sample_count"]}

    def delete_identity(self, name: str) -> bool:
        with self._lock:
            if name not in self._meta:
                return False
            idxs = [i for i, y in enumerate(self._raw_y) if y != name]
            self._raw_X = [self._raw_X[i] for i in idxs]
            self._raw_y = [self._raw_y[i] for i in idxs]
            del self._meta[name]
            self._templates.pop(name, None)
            self._trained = False
        self._retrain()
        return True

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self) -> dict:
        """
        (Re)train PCA + SVM on all registered samples.
        Requires ≥ 2 distinct identities.
        """
        with self._lock:
            names  = list(set(self._raw_y))
            n_samp = len(self._raw_X)

        if len(names) < 2:
            return {"ok": False, "error": "Need ≥ 2 registered identities to train"}
        if n_samp < 4:
            return {"ok": False, "error": "Need more samples"}

        t0 = time.time()
        X  = np.array(self._raw_X, dtype=np.float32)
        y  = np.array(self._raw_y)

        # PCA compression
        n_comp = min(n_samp - 1, EMBED_DIM, X.shape[1])
        pca    = PCA(n_components=n_comp, random_state=42, svd_solver="auto")
        X_pca  = normalize(pca.fit_transform(X))

        # Label encode
        le   = LabelEncoder()
        y_enc = le.fit_transform(y)

        # SVM with RBF kernel
        clf = SVC(
            kernel="rbf", C=5.0, gamma="scale",
            probability=True, class_weight="balanced", random_state=42
        )
        clf.fit(X_pca, y_enc)

        # Build per-identity mean templates
        templates = {}
        for name in names:
            mask = (y == name)
            templates[name] = X_pca[mask].mean(axis=0)
            templates[name] /= np.linalg.norm(templates[name]) + 1e-8

        elapsed = time.time() - t0

        with self._lock:
            self._pca       = pca
            self._clf       = clf
            self._le        = le
            self._templates = templates
            self._trained   = True

        return {
            "ok":          True,
            "identities":  len(names),
            "samples":     n_samp,
            "pca_dims":    n_comp,
            "elapsed_s":   round(elapsed, 3),
            "expl_var":    round(float(pca.explained_variance_ratio_.sum()), 4),
        }

    def _retrain(self):
        if len(set(self._raw_y)) >= 2:
            self.train()

    # ── Identification ────────────────────────────────────────────────────────

    def identify(self, gray_face, threshold: float = 0.55) -> dict:
        """
        Identify who is in a face.
        Returns: {name, confidence, method, all_scores, unknown}
        """
        if not self._trained:
            return {"name": "Unknown", "confidence": 0.0, "unknown": True,
                    "error": "Model not trained – register more faces"}

        feat = extract_raw_features(gray_face)
        with self._lock:
            pca  = self._pca
            clf  = self._clf
            le   = self._le
            tmpl = dict(self._templates)

        embed = normalize(pca.transform([feat]))[0]

        # SVM prediction
        svm_proba = clf.predict_proba([embed])[0]
        svm_cls   = int(clf.predict([embed])[0])
        svm_name  = le.inverse_transform([svm_cls])[0]
        svm_conf  = float(svm_proba.max())

        # Cosine similarity against templates (backup)
        cosine_scores = {}
        for name, t in tmpl.items():
            cosine_scores[name] = float(1.0 - cosine_dist(embed, t))
        best_cosine = max(cosine_scores, key=cosine_scores.get) if cosine_scores else "Unknown"
        best_cos_v  = cosine_scores.get(best_cosine, 0.0)

        # Fuse: weighted average
        fused_conf = 0.65 * svm_conf + 0.35 * best_cos_v

        # Agreement bonus
        if svm_name == best_cosine:
            fused_conf = min(1.0, fused_conf * 1.08)
            final_name = svm_name
        else:
            # Disagree – trust cosine if much stronger
            if best_cos_v > svm_conf * 1.3:
                final_name = best_cosine
                fused_conf = best_cos_v * 0.85
            else:
                final_name = svm_name
                fused_conf = fused_conf * 0.82

        if fused_conf < threshold:
            final_name = "Unknown"

        # Update verified count
        if final_name != "Unknown":
            with self._lock:
                if final_name in self._meta:
                    self._meta[final_name]["verified_count"] = \
                        self._meta[final_name].get("verified_count", 0) + 1

        return {
            "name":        final_name,
            "confidence":  round(float(fused_conf), 4),
            "svm_name":    svm_name,
            "svm_conf":    round(float(svm_conf), 4),
            "cosine_name": best_cosine,
            "cosine_conf": round(float(best_cos_v), 4),
            "all_scores":  {k: round(v, 3) for k, v in cosine_scores.items()},
            "unknown":     final_name == "Unknown",
            "embed_dim":   len(embed),
        }

    def verify(self, gray_face1, gray_face2, threshold: float = 0.6) -> dict:
        """
        Verify whether two face images are the same person.
        Returns: {same, confidence, distance}
        """
        feat1 = extract_raw_features(gray_face1)
        feat2 = extract_raw_features(gray_face2)

        if self._trained:
            with self._lock:
                pca = self._pca
            e1 = normalize(pca.transform([feat1]))[0]
            e2 = normalize(pca.transform([feat2]))[0]
        else:
            e1 = feat1 / (np.linalg.norm(feat1) + 1e-8)
            e2 = feat2 / (np.linalg.norm(feat2) + 1e-8)

        dist = float(cosine_dist(e1, e2))
        conf = max(0.0, min(1.0, 1.0 - dist))
        same = conf >= threshold

        return {
            "same":       same,
            "confidence": round(conf, 4),
            "distance":   round(dist, 4),
            "threshold":  threshold,
        }

    # ── Info ──────────────────────────────────────────────────────────────────

    def identities(self) -> list:
        with self._lock:
            return [
                {
                    "name":            n,
                    "sample_count":    d.get("sample_count", 0),
                    "verified_count":  d.get("verified_count", 0),
                    "registered_at":   d.get("registered_at", ""),
                }
                for n, d in self._meta.items()
            ]

    def status(self) -> dict:
        with self._lock:
            names = list(set(self._raw_y))
        return {
            "trained":     self._trained,
            "identities":  len(names),
            "samples":     len(self._raw_X),
            "embed_dim":   EMBED_DIM,
            "pca_dims":    int(self._pca.n_components_) if self._pca else 0,
        }
