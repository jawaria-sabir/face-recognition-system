"""
app.py  –  Face Recognition System API
Dependencies: flask, opencv-python, numpy, scikit-learn, scipy
"""
import os, sys, json
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, Response

BASE  = os.path.dirname(os.path.abspath(__file__))
ROOT  = os.path.dirname(BASE)
FRONT = os.path.join(ROOT, "frontend")
sys.path.insert(0, BASE)

import database as db
from detector import FaceDetector
from embedder import FaceRecognizer

app      = Flask(__name__, static_folder=FRONT, static_url_path="")
detector = FaceDetector()
recognizer = FaceRecognizer()

# ── CORS ──────────────────────────────────────────────────────────────────────
@app.after_request
def cors(r):
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    r.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    return r

@app.route("/api/<path:p>", methods=["OPTIONS"])
def opts(p): return jsonify({}), 200

# ── Auth ──────────────────────────────────────────────────────────────────────
def _tok():
    return (request.headers.get("Authorization") or "").replace("Bearer ", "").strip()
def _user():
    return db.verify_tok(_tok())
def _auth():
    u = _user()
    return (u, None) if u else (None, (jsonify({"error": "Unauthorised"}), 401))

@app.post("/api/auth/login")
def login():
    d = request.get_json(force=True) or {}
    t = db.login(d.get("username",""), d.get("password",""))
    if not t: return jsonify({"error": "Invalid credentials"}), 401
    return jsonify({"token": t, "username": d["username"]}), 200

# ── Stats ──────────────────────────────────────────────────────────────────────
@app.get("/api/stats")
def get_stats():
    s = db.stats()
    s.update(recognizer.status())
    return jsonify(s)

# ── Identities ─────────────────────────────────────────────────────────────────
@app.get("/api/identities")
def get_identities():
    return jsonify(db.get_identities())

@app.post("/api/identities")
def add_identity():
    u, e = _auth()
    if e: return e
    d    = request.get_json(force=True) or {}
    name = (d.get("name") or "").strip()
    if not name: return jsonify({"error": "Name required"}), 400
    db.upsert_identity(name, d.get("label",""), d.get("department",""))
    return jsonify({"ok": True, "name": name}), 201

@app.route("/api/identities/<name>", methods=["DELETE"])
def del_identity(name):
    u, e = _auth()
    if e: return e
    recognizer.delete_identity(name)
    recognizer.save()
    db.delete_identity(name)
    return jsonify({"ok": True})

# ── Registration ───────────────────────────────────────────────────────────────
@app.post("/api/register")
def register():
    """
    POST {name, image_b64, label?, department?}
    Registers one face sample for an identity.
    """
    u, e = _auth()
    if e: return e
    d       = request.get_json(force=True) or {}
    name    = (d.get("name") or "").strip()
    img_b64 = (d.get("image_b64") or "").strip()
    if not name or not img_b64:
        return jsonify({"error": "name and image_b64 required"}), 400

    try:
        frame = FaceDetector.b64_to_frame(img_b64)
    except Exception as ex:
        return jsonify({"error": f"Bad image: {ex}"}), 400

    faces = detector.detect(frame)
    if not faces:
        return jsonify({"error": "No face detected – improve lighting or move closer", "faces": 0}), 422
    if len(faces) > 1:
        return jsonify({"error": "Multiple faces detected – use a solo image", "faces": len(faces)}), 422

    result = recognizer.register(name, faces[0]["aligned"])
    recognizer.save()
    db.upsert_identity(name, d.get("label",""), d.get("department",""),
                       result["sample_count"])
    return jsonify({
        "ok":           True,
        "name":         name,
        "sample_count": result["sample_count"],
        "message":      f"Sample {result['sample_count']} registered. Capture 8–15 for best accuracy.",
    })

# ── Train ──────────────────────────────────────────────────────────────────────
@app.post("/api/train")
def train():
    u, e = _auth()
    if e: return e
    result = recognizer.train()
    if result["ok"]:
        recognizer.save()
    return jsonify(result), (200 if result["ok"] else 400)

# ── Identify ───────────────────────────────────────────────────────────────────
@app.post("/api/identify")
def identify():
    """
    POST {image_b64, session_id?}
    Returns: {faces: [{name, confidence, box, ...}], annotated_b64}
    """
    d          = request.get_json(force=True) or {}
    img_b64    = (d.get("image_b64") or "").strip()
    session_id = (d.get("session_id") or "").strip()

    if not img_b64:
        return jsonify({"error": "image_b64 required"}), 400

    try:
        frame = FaceDetector.b64_to_frame(img_b64)
    except Exception as ex:
        return jsonify({"error": f"Bad image: {ex}"}), 400

    detections = detector.detect(frame)
    results    = []

    for det in detections:
        res = recognizer.identify(det["aligned"])
        results.append({**res, "box": det["box"], "landmarks": det["landmarks"]})

        # Log + attendance
        if not res["unknown"]:
            db.log_recognition(res["name"], res["confidence"], "identify", session_id)
            if session_id:
                db.mark_attendance(session_id, res["name"], res["confidence"])
        else:
            db.log_recognition("Unknown", res["confidence"], "identify", session_id)

    annotated     = detector.annotate(frame, detections, results)
    annotated_b64 = FaceDetector.frame_to_b64(annotated, quality=72)

    return jsonify({
        "faces":         results,
        "annotated_b64": annotated_b64,
        "face_count":    len(results),
        "ts":            datetime.now().isoformat(),
    })

# ── Verify ─────────────────────────────────────────────────────────────────────
@app.post("/api/verify")
def verify():
    """
    POST {image1_b64, image2_b64}
    Returns: {same, confidence, distance, face1_b64, face2_b64}
    """
    d = request.get_json(force=True) or {}
    b1, b2 = (d.get("image1_b64") or "").strip(), (d.get("image2_b64") or "").strip()
    if not b1 or not b2:
        return jsonify({"error": "image1_b64 and image2_b64 required"}), 400

    try:
        f1 = FaceDetector.b64_to_frame(b1)
        f2 = FaceDetector.b64_to_frame(b2)
    except Exception as ex:
        return jsonify({"error": f"Bad image: {ex}"}), 400

    d1 = detector.detect(f1)
    d2 = detector.detect(f2)

    if not d1: return jsonify({"error": "No face in image 1"}), 422
    if not d2: return jsonify({"error": "No face in image 2"}), 422

    result = recognizer.verify(d1[0]["aligned"], d2[0]["aligned"])
    db.log_recognition("verify", result["confidence"], "verify", "")
    return jsonify(result)

# ── Enrolled list ──────────────────────────────────────────────────────────────
@app.get("/api/enrolled")
def enrolled():
    return jsonify(recognizer.identities())

# ── Sessions ───────────────────────────────────────────────────────────────────
@app.get("/api/sessions")
def sessions():
    ao = request.args.get("active") == "1"
    return jsonify(db.get_sessions(ao))

@app.post("/api/sessions")
def new_session():
    u, e = _auth()
    if e: return e
    d   = request.get_json(force=True) or {}
    nm  = (d.get("name") or "").strip()
    if not nm: return jsonify({"error": "Name required"}), 400
    sid = db.create_session(nm, d.get("context",""))
    return jsonify({"ok": True, "session_id": sid, "name": nm}), 201

@app.post("/api/sessions/<sid>/end")
def end_session(sid):
    u, e = _auth()
    if e: return e
    db.end_session(sid)
    return jsonify({"ok": True})

@app.get("/api/sessions/<sid>/attendance")
def session_att(sid):
    return jsonify(db.get_session_attendance(sid))

# ── History & reports ──────────────────────────────────────────────────────────
@app.get("/api/history")
def history():
    identity = request.args.get("identity")
    limit    = int(request.args.get("limit", 100))
    return jsonify(db.get_history(limit, identity))

@app.get("/api/report")
def report_json():
    return jsonify(db.report(request.args.get("from"), request.args.get("to")))

@app.get("/api/report/csv")
def report_csv():
    rows  = db.report(request.args.get("from"), request.args.get("to"))
    lines = ["Identity,Confidence,Method,Session,Timestamp"]
    for r in rows:
        lines.append(",".join([
            f'"{r["identity"]}"', f'{r["confidence"]:.3f}',
            r["method"], f'"{r.get("session_id","")}"', f'"{r["ts"]}"'
        ]))
    return Response("\n".join(lines), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=recognition_report.csv"})

# ── Frontend ───────────────────────────────────────────────────────────────────
@app.get("/")
def index(): return send_from_directory(FRONT, "index.html")

@app.get("/<path:fn>")
def static_f(fn):
    fp = os.path.join(FRONT, fn)
    if os.path.isfile(fp): return send_from_directory(FRONT, fn)
    return send_from_directory(FRONT, "index.html")

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    db.init_db()
    st = recognizer.status()
    print("\n" + "="*60)
    print("  🧠  FaceRecog – Deep Learning Face Recognition System")
    print("="*60)
    print(f"  URL       →  http://localhost:5000")
    print(f"  Login     →  admin / admin123")
    print(f"  Model     →  {'✅ Trained' if st['trained'] else '⚠️  Not trained yet'}")
    print(f"  Identities→  {st['identities']}")
    print("="*60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
