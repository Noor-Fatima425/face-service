from flask import Flask, request, jsonify
from flask_cors import CORS
import firebase_admin
from firebase_admin import credentials, firestore
import face_recognition
import numpy as np
import requests
import cv2
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Firebase init
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

def load_image_from_url(url):
    response = requests.get(url)
    image = np.asarray(bytearray(response.content), dtype=np.uint8)
    return cv2.imdecode(image, cv2.IMREAD_COLOR)

@app.route("/")
def home():
    return "Face service running"

# 🔹 Called AFTER student enrollment
@app.route("/generate-embeddings", methods=["POST"])
def generate_embeddings():
    data = request.json
    uid = data.get("studentUid")
    photos = data.get("photos", [])

    if not uid or not photos:
        return jsonify({"error": "Missing data"}), 400

    embeddings = []

    for url in photos:
        img = load_image_from_url(url)
        encodings = face_recognition.face_encodings(img)
        if encodings:
            embeddings.append(encodings[0].tolist())

    if not embeddings:
        return jsonify({"error": "No face detected"}), 400

    db.collection("face_embeddings").document(uid).set({
        "embeddings": embeddings,
        "updatedAt": firestore.SERVER_TIMESTAMP
    })

    return jsonify({
        "message": "Face embeddings stored",
        "count": len(embeddings)
    })

# 🔹 Called AFTER lecturer uploads group photo
@app.route("/mark-attendance", methods=["POST"])
def mark_attendance():
    data = request.json
    photo_url = data.get("groupPhoto")
    course = data.get("course")

    if not photo_url or not course:
        return jsonify({"error": "Missing data"}), 400

    group_img = load_image_from_url(photo_url)
    group_faces = face_recognition.face_encodings(group_img)

    if not group_faces:
        return jsonify({"message": "No faces found"}), 200

    students = db.collection("face_embeddings").stream()
    present_students = []

    for doc in students:
        uid = doc.id
        known_embeddings = [np.array(e) for e in doc.to_dict()["embeddings"]]

        for face in group_faces:
            matches = face_recognition.compare_faces(
                known_embeddings, face, tolerance=0.45
            )
            if True in matches:
                present_students.append(uid)
                break

    today = datetime.utcnow().strftime("%Y-%m-%d")
    for uid in present_students:
        db.collection("attendance") \
          .document(today) \
          .collection(course) \
          .document(uid) \
          .set({
              "present": True,
              "timestamp": firestore.SERVER_TIMESTAMP
          })

    return jsonify({
        "present": present_students
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
