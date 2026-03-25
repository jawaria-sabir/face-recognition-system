"""
detector.py  –  Face Detection, Alignment & Preprocessing
Uses OpenCV Haar Cascade + eye detection for 5-point alignment.
"""
import cv2
import numpy as np
import base64
import os

# Cascade paths
_FACE_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_EYE_CASCADE  = cv2.data.haarcascades + "haarcascade_eye.xml"
_FACE_ALT     = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"

ALIGNED_SIZE = (96, 96)


class FaceDetector:
    def __init__(self):
        self._det  = cv2.CascadeClassifier(_FACE_CASCADE)
        self._det2 = cv2.CascadeClassifier(_FACE_ALT)
        self._eyes = cv2.CascadeClassifier(_EYE_CASCADE)
        if self._det.empty():
            raise RuntimeError("Cannot load face cascade")

    # ── Detection ────────────────────────────────────────────────────────────

    def detect(self, frame, min_size=50) -> list[dict]:
        """
        Detect all faces in frame.
        Returns list of dicts: {box, gray, aligned, confidence}
        """
        gray  = _to_gray(frame)
        # Try primary cascade
        boxes = _cascade_detect(self._det, gray, min_size)
        # If nothing found, try alt cascade
        if len(boxes) == 0:
            boxes = _cascade_detect(self._det2, gray, min_size)

        results = []
        for (x, y, w, h) in boxes:
            face_gray = gray[y:y+h, x:x+w]
            aligned   = self.align(face_gray)
            results.append({
                "box":       [int(x), int(y), int(w), int(h)],
                "gray":      face_gray,
                "aligned":   aligned,
                "landmarks": self._eye_landmarks(face_gray),
            })
        return results

    def align(self, face_gray) -> np.ndarray:
        """
        Eye-aligned face crop → fixed size.
        Falls back to simple resize if eyes can't be detected.
        """
        eyes = self._eyes.detectMultiScale(
            face_gray, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15)
        )
        if len(eyes) >= 2:
            eyes = sorted(eyes, key=lambda e: e[0])
            (ex1, ey1, ew1, eh1) = eyes[0]
            (ex2, ey2, ew2, eh2) = eyes[1]
            cx1 = ex1 + ew1 // 2
            cy1 = ey1 + eh1 // 2
            cx2 = ex2 + ew2 // 2
            cy2 = ey2 + eh2 // 2
            # Rotation angle
            dy, dx = cy2 - cy1, cx2 - cx1
            angle  = np.degrees(np.arctan2(dy, dx))
            h, w   = face_gray.shape
            center = (w // 2, h // 2)
            M      = cv2.getRotationMatrix2D(center, angle, 1.0)
            aligned = cv2.warpAffine(face_gray, M, (w, h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT)
            return cv2.resize(aligned, ALIGNED_SIZE)
        # Fallback
        return cv2.resize(face_gray, ALIGNED_SIZE)

    def _eye_landmarks(self, face_gray):
        eyes = self._eyes.detectMultiScale(
            face_gray, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12)
        )
        if len(eyes) >= 2:
            eyes = sorted(eyes, key=lambda e: e[0])
            return [
                [int(eyes[0][0] + eyes[0][2]//2), int(eyes[0][1] + eyes[0][3]//2)],
                [int(eyes[1][0] + eyes[1][2]//2), int(eyes[1][1] + eyes[1][3]//2)],
            ]
        return []

    # ── Annotation ───────────────────────────────────────────────────────────

    def annotate(self, frame, detections: list, results: list = None) -> np.ndarray:
        """
        Draw bounding boxes, landmarks and labels on a copy of frame.
        detections: list of {box, landmarks}
        results:    list of {name, confidence, unknown} (parallel to detections)
        """
        out = frame.copy()
        H, W = out.shape[:2]

        for i, det in enumerate(detections):
            x, y, w, h = det["box"]
            res  = results[i] if (results and i < len(results)) else {}
            name = res.get("name", "?")
            conf = res.get("confidence", 0.0)
            unk  = res.get("unknown", True)

            # Colour coding
            if unk:
                col = (30, 50, 255)   # red  – unknown
            elif conf > 0.80:
                col = (0, 230, 110)   # green – high confidence
            elif conf > 0.60:
                col = (0, 200, 255)   # amber – medium
            else:
                col = (0, 120, 255)   # orange – low

            # Main rectangle
            cv2.rectangle(out, (x, y), (x+w, y+h), col, 2)

            # Corner accents
            cl = max(12, w // 6)
            for (px, py, sx, sy) in [
                (x,   y,    1,  1), (x+w, y,   -1,  1),
                (x,   y+h,  1, -1), (x+w, y+h, -1, -1),
            ]:
                cv2.line(out, (px, py), (px + sx*cl, py), col, 3)
                cv2.line(out, (px, py), (px, py + sy*cl), col, 3)

            # Eye landmarks
            for lm in det.get("landmarks", []):
                cv2.circle(out, tuple(map(int, [x + lm[0], y + lm[1]])), 3, col, -1)

            # Label
            lbl = f"{name}" if name != "Unknown" else "Unknown"
            if name != "Unknown":
                lbl += f"  {conf*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            ty = max(y - 6, th + 4)
            cv2.rectangle(out, (x, ty - th - 6), (x + tw + 8, ty + 2), col, -1)
            cv2.putText(out, lbl, (x + 4, ty - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 1, cv2.LINE_AA)

            # Confidence bar
            bar_w = int(w * conf)
            cv2.rectangle(out, (x, y+h+2), (x+w, y+h+8), (40, 40, 40), -1)
            cv2.rectangle(out, (x, y+h+2), (x+bar_w, y+h+8), col, -1)

        # HUD overlay
        ts = datetime.now_str()
        cv2.putText(out, ts, (8, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(out, f"FACES: {len(detections)}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
        return out

    # ── Image I/O ────────────────────────────────────────────────────────────

    @staticmethod
    def b64_to_frame(s: str) -> np.ndarray:
        if "," in s:
            s = s.split(",", 1)[1]
        data = base64.b64decode(s)
        arr  = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    @staticmethod
    def frame_to_b64(frame: np.ndarray, quality=75) -> str:
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return base64.b64encode(buf).decode()


# ── Helpers ───────────────────────────────────────────────────────────────────

class datetime:
    @staticmethod
    def now_str():
        from datetime import datetime as _dt
        return _dt.now().strftime("%d %b %Y  %H:%M:%S")


def _to_gray(frame):
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _cascade_detect(cascade, gray, min_size):
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.12,
        minNeighbors=5,
        minSize=(min_size, min_size),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return list(faces) if len(faces) > 0 else []
