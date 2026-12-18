import os, io, sqlite3, uuid
from datetime import datetime, timezone
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
DB_PATH = BASE_DIR / "history.db"
ALLOWED = {"jpg", "jpeg", "png", "webp"}
MAX_BYTES = 12 * 1024 * 1024
MODEL_ID = os.getenv("MODEL_ID", "Imagers/imager-1-pro")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
detector = None
model_error = None

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                result TEXT NOT NULL,
                ai_probability REAL NOT NULL,
                real_probability REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def load_detector():
    global detector, model_error
    if detector is not None:
        return detector
    try:
        import torch
        from transformers import pipeline
        device = 0 if torch.cuda.is_available() else -1
        detector = pipeline(
            "image-classification",
            model=MODEL_ID,
            device=device
        )
        model_error = None
        return detector
    except Exception as exc:
        model_error = str(exc)
        raise RuntimeError(
            "Could not load the AI detector model. Check your internet connection "
            "and installed dependencies. Details: " + model_error
        )

def label_probability(predictions):
    ai_score = None
    real_score = None
    for item in predictions:
        label = str(item.get("label", "")).lower().replace("_", " ").replace("-", " ")
        score = float(item.get("score", 0))
        if any(word in label for word in ("fake", "ai", "artificial", "synthetic", "generated")):
            ai_score = max(ai_score or 0, score)
        elif any(word in label for word in ("real", "photo", "authentic", "human")):
            real_score = max(real_score or 0, score)

    # Most binary classifiers expose one class for each side. If labels are unfamiliar,
    # do not silently pretend the score has a known meaning.
    if ai_score is None and real_score is None:
        raise RuntimeError("The model returned unfamiliar class labels: " +
                           ", ".join(str(x.get("label")) for x in predictions))
    if ai_score is None:
        ai_score = max(0.0, 1.0 - (real_score or 0.0))
    if real_score is None:
        real_score = max(0.0, 1.0 - ai_score)
    total = ai_score + real_score
    if total > 0:
        ai_score, real_score = ai_score / total, real_score / total
    return ai_score, real_score

@app.route("/")
def index():
    return render_template("index.html", model_id=MODEL_ID)

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_ID, "model_loaded": detector is not None,
                    "model_error": model_error})

@app.route("/api/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "Choose an image to analyse."}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "No image selected."}), 400
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED:
        return jsonify({"error": "Unsupported file type. Use JPG, JPEG, PNG or WEBP."}), 400

    raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        return jsonify({"error": "Image is too large. Maximum size is 12 MB."}), 413
    try:
        image = Image.open(io.BytesIO(raw))
        image.verify()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "This file is not a valid image."}), 400

    try:
        model = load_detector()
        predictions = model(image)
        ai, real = label_probability(predictions)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 503

    # A deliberately cautious three-way interpretation.
    if ai >= 0.65:
        result = "Likely AI-generated"
    elif ai <= 0.35:
        result = "Likely real"
    else:
        result = "Inconclusive"

    safe_name = secure_filename(file.filename) or "uploaded-image"
    stamp = datetime.now(timezone.utc).isoformat()
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO scans(filename,result,ai_probability,real_probability,created_at) VALUES(?,?,?,?,?)",
            (safe_name, result, ai, real, stamp)
        )
        scan_id = cur.lastrowid

    return jsonify({
        "id": scan_id,
        "filename": safe_name,
        "result": result,
        "ai_probability": round(ai * 100, 1),
        "real_probability": round(real * 100, 1),
        "model": MODEL_ID,
        "note": "Probabilistic model estimate, not proof of image origin."
    })

@app.route("/api/history")
def history():
    with db() as conn:
        rows = conn.execute(
            "SELECT id,filename,result,ai_probability,real_probability,created_at FROM scans ORDER BY id DESC LIMIT 30"
        ).fetchall()
    return jsonify([{
        "id": r["id"], "filename": r["filename"], "result": r["result"],
        "ai_probability": round(r["ai_probability"] * 100, 1),
        "real_probability": round(r["real_probability"] * 100, 1),
        "created_at": r["created_at"]
    } for r in rows])

@app.route("/api/history", methods=["DELETE"])
def clear_history():
    with db() as conn:
        conn.execute("DELETE FROM scans")
    return jsonify({"message": "History cleared."})

@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Image is too large. Maximum size is 12 MB."}), 413

if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
