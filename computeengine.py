from flask import Flask, request, jsonify, send_from_directory
from ultralytics import YOLO
import os
import cv2
import requests
import sqlite3
import pandas as pd
import pathlib
import json
from datetime import datetime
from werkzeug.utils import secure_filename

DEVICE_CODE = "IOLT-00001"
API_TOKEN = "0c098ff7-2c19-4c36-ac8f-edc2aa3fd203"
API_URL = "https://c-dews.synqbox.com/api/v1/device-data"

BASE_DIR = os.getcwd()
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DB_DIR = os.path.join(BASE_DIR, "database")
JSON_DIR = os.path.join(DB_DIR, "json_logs")
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.pt")

CONF_THRESHOLD = 0.4

for path in [UPLOAD_DIR, RESULTS_DIR, DB_DIR, JSON_DIR, os.path.dirname(MODEL_PATH)]:
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, "egg_results.db")
CSV_PATH = os.path.join(DB_DIR, "egg_results.csv")

model = YOLO(MODEL_PATH)

app = Flask(__name__)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute(
    """
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    device_code TEXT,
    image_path TEXT,
    binary_image_path TEXT,
    annotated_image_path TEXT,
    egg_count INTEGER
)
"""
)
conn.commit()


def save_json_result(data, filename):
    json_path = os.path.join(JSON_DIR, filename)
    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)
    return json_path


def to_binary(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    binary_path = os.path.join(
        RESULTS_DIR, os.path.basename(image_path).rsplit(".", 1)[0] + "_binary.jpg"
    )
    cv2.imwrite(binary_path, binary)
    return binary_path


def detect_eggs(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return 0, None

    results = model(image_path)[0]
    egg_count = 0

    for box in results.boxes:
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = model.names[int(box.cls[0])]

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            img,
            f"{label} ({conf:.2f})",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        egg_count += 1  # Each bounding box = one egg

    annotated_path = os.path.join(
        RESULTS_DIR, os.path.basename(image_path).rsplit(".", 1)[0] + "_annotated.jpg"
    )
    cv2.imwrite(annotated_path, img)

    return egg_count, annotated_path


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_DIR, filename)
    file.save(upload_path)

    binary_path = to_binary(upload_path)
    egg_count, annotated_path = detect_eggs(upload_path)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute(
        """
        INSERT INTO results (
            timestamp,
            device_code,
            image_path,
            binary_image_path,
            annotated_image_path,
            egg_count
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """,
        (timestamp, DEVICE_CODE, upload_path, binary_path, annotated_path, egg_count),
    )
    conn.commit()

    df = pd.read_sql_query("SELECT * FROM results", conn)
    df.to_csv(CSV_PATH, index=False)

    image_url = request.host_url + "files/" + os.path.basename(upload_path)
    binary_url = (
        request.host_url + "files/" + os.path.basename(binary_path)
        if binary_path
        else None
    )
    annotated_url = (
        request.host_url + "files/" + os.path.basename(annotated_path)
        if annotated_path
        else None
    )

    json_data = {
        "timestamp": timestamp,
        "device_code": DEVICE_CODE,
        "egg_count": egg_count,
        "image_original": image_url,
        "image_binary": binary_url,
        "image_annotated": annotated_url,
    }

    json_filename = os.path.splitext(filename)[0] + "_result.json"
    save_json_result(json_data, json_filename)
    json_url = request.host_url + "files/" + json_filename

    payload = {
        "device_code": DEVICE_CODE,
        "image_original": image_url,
        "image_processed": annotated_url,
        "egg_counts": egg_count,
        "datetime_captured": timestamp,
        "api_token": API_TOKEN,
    }

    try:
        r = requests.post(API_URL, data=payload, timeout=10)
        api_response = r.text
    except Exception:
        api_response = "Failed to send"

    return jsonify(
        {
            "timestamp": timestamp,
            "device_code": DEVICE_CODE,
            "egg_count": egg_count,
            "image_url": image_url,
            "binary_image_url": binary_url,
            "annotated_image_url": annotated_url,
            "json_result_url": json_url,
            "api_response": api_response,
        }
    )


@app.route("/files/<path:filename>")
def serve_file(filename):
    for folder in [UPLOAD_DIR, RESULTS_DIR, JSON_DIR]:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return send_from_directory(folder, filename)
    return jsonify({"error": "File not found"}), 404


@app.route("/")
def home():
    return jsonify(
        {
            "message": "CDEWS Egg Detection API Running",
            "predict_endpoint": request.host_url + "predict",
            "device_code": DEVICE_CODE,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
