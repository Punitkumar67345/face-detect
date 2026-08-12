from flask import Flask, render_template, request, jsonify
import base64
import cv2
import numpy as np
import torch


# =========================================================
# PyTorch compatibility for HSEmotion
# =========================================================

_original_torch_load = torch.load


def compatible_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)


torch.load = compatible_torch_load


# =========================================================
# HSEmotion
# =========================================================

from hsemotion.facial_emotions import HSEmotionRecognizer


# =========================================================
# Flask App
# =========================================================

app = Flask(__name__)


# =========================================================
# Face Detectors
# =========================================================

cascade_paths = [
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml",

    cv2.data.haarcascades +
    "haarcascade_frontalface_alt2.xml",

    cv2.data.haarcascades +
    "haarcascade_frontalface_alt.xml"
]


face_detectors = []

for path in cascade_paths:

    detector = cv2.CascadeClassifier(path)

    if not detector.empty():
        face_detectors.append(detector)


print("Face detectors loaded:", len(face_detectors))


# =========================================================
# Emotion Model
# =========================================================

emotion_model = HSEmotionRecognizer(
    model_name="enet_b0_8_best_afew",
    device="cpu"
)

print("Emotion model loaded successfully!")


# =========================================================
# 8 EMOTIONS
# =========================================================

emotion_display = {

    "Anger": {
        "name": "Angry",
        "emoji": "😠"
    },

    "Contempt": {
        "name": "Contempt",
        "emoji": "😏"
    },

    "Disgust": {
        "name": "Disgust",
        "emoji": "🤢"
    },

    "Fear": {
        "name": "Scared",
        "emoji": "😨"
    },

    "Happiness": {
        "name": "Happy",
        "emoji": "😊"
    },

    "Neutral": {
        "name": "Neutral",
        "emoji": "😐"
    },

    "Sadness": {
        "name": "Sad",
        "emoji": "😢"
    },

    "Surprise": {
        "name": "Surprised",
        "emoji": "😲"
    }
}


# =========================================================
# HOME PAGE
# =========================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# =========================================================
# DETECTION PAGE
# =========================================================

@app.route("/detect")
def detect():

    return render_template(
        "detect.html"
    )


# =========================================================
# FACE DETECTION
# =========================================================

def detect_faces(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    equalized = cv2.equalizeHist(
        gray
    )

    all_faces = []


    # ---------------------------------------------
    # Try multiple detectors
    # ---------------------------------------------

    for detector in face_detectors:

        for image in [gray, equalized]:

            faces = detector.detectMultiScale(

                image,

                scaleFactor=1.05,

                minNeighbors=3,

                minSize=(25, 25),

                maxSize=(500, 500)
            )


            for face in faces:

                all_faces.append(
                    face
                )


    if len(all_faces) == 0:

        return []


    # ---------------------------------------------
    # Largest faces first
    # ---------------------------------------------

    all_faces = sorted(

        all_faces,

        key=lambda f:
            f[2] * f[3],

        reverse=True
    )


    final_faces = []


    # ---------------------------------------------
    # Remove duplicates
    # ---------------------------------------------

    for face in all_faces:

        x, y, w, h = face

        duplicate = False


        for existing in final_faces:

            ex, ey, ew, eh = existing


            center_x = x + w / 2
            center_y = y + h / 2

            existing_center_x = ex + ew / 2
            existing_center_y = ey + eh / 2


            distance = (

                (center_x - existing_center_x) ** 2

                +

                (center_y - existing_center_y) ** 2

            ) ** 0.5


            if distance < min(w, h) * 0.5:

                duplicate = True

                break


        if not duplicate:

            final_faces.append(
                face
            )


        if len(final_faces) >= 5:

            break


    return final_faces


# =========================================================
# PROCESS WEBCAM FRAME
# =========================================================

@app.route(
    "/process_frame",
    methods=["POST"]
)
def process_frame():

    try:

        # -----------------------------------------
        # Receive JSON
        # -----------------------------------------

        data = request.get_json()


        if not data:

            return jsonify({

                "success": False,

                "message":
                    "No data received"

            })


        if "image" not in data:

            return jsonify({

                "success": False,

                "message":
                    "No image received"

            })


        # -----------------------------------------
        # Base64
        # -----------------------------------------

        image_data = data["image"]


        if "," in image_data:

            image_data = image_data.split(
                ",",
                1
            )[1]


        # -----------------------------------------
        # Decode image
        # -----------------------------------------

        image_bytes = base64.b64decode(
            image_data
        )


        image_array = np.frombuffer(

            image_bytes,

            dtype=np.uint8
        )


        frame = cv2.imdecode(

            image_array,

            cv2.IMREAD_COLOR
        )


        if frame is None:

            return jsonify({

                "success": False,

                "message":
                    "Image decoding failed"

            })


        print(
            "Frame received:",
            frame.shape
        )


        # -----------------------------------------
        # Resize
        # -----------------------------------------

        max_width = 960


        if frame.shape[1] > max_width:

            scale = (
                max_width /
                frame.shape[1]
            )


            frame = cv2.resize(

                frame,

                None,

                fx=scale,

                fy=scale,

                interpolation=cv2.INTER_AREA
            )


        # -----------------------------------------
        # Detect face
        # -----------------------------------------

        faces = detect_faces(
            frame
        )


        print(
            "Faces detected:",
            len(faces)
        )


        # -----------------------------------------
        # No face
        # -----------------------------------------

        if len(faces) == 0:

            return jsonify({

                "success": True,

                "face_detected": False,

                "face_count": 0,

                "faces": [],

                "emotion": None,

                "confidence": 0

            })


        # -----------------------------------------
        # Face coordinates
        # -----------------------------------------

        face_list = []


        for (
            x,
            y,
            w,
            h
        ) in faces:

            face_list.append({

                "x": int(x),

                "y": int(y),

                "width": int(w),

                "height": int(h)

            })


        # -----------------------------------------
        # Select largest face
        # -----------------------------------------

        x, y, w, h = max(

            faces,

            key=lambda f:
                f[2] * f[3]
        )


        # -----------------------------------------
        # Face padding
        # -----------------------------------------

        padding = 15


        x1 = max(
            0,
            x - padding
        )

        y1 = max(
            0,
            y - padding
        )

        x2 = min(

            frame.shape[1],

            x + w + padding
        )

        y2 = min(

            frame.shape[0],

            y + h + padding
        )


        face = frame[
            y1:y2,
            x1:x2
        ]


        if face.size == 0:

            return jsonify({

                "success": False,

                "message":
                    "Face crop failed"

            })


        # -----------------------------------------
        # BGR → RGB
        # -----------------------------------------

        face_rgb = cv2.cvtColor(

            face,

            cv2.COLOR_BGR2RGB
        )


        # -----------------------------------------
        # EMOTION PREDICTION
        # -----------------------------------------

        emotion, scores = (
            emotion_model.predict_emotions(

                face_rgb,

                logits=False
            )
        )


        # -----------------------------------------
        # Get confidence
        # -----------------------------------------

        confidence = 0.0


        if isinstance(
            scores,
            dict
        ):

            confidence = float(
                scores.get(
                    emotion,
                    0
                )
            )

        else:

            try:

                confidence = float(
                    np.max(scores)
                )

            except Exception:

                confidence = 0.0


        # -----------------------------------------
        # Get display information
        # -----------------------------------------

        if emotion in emotion_display:

            display_name = (
                emotion_display[
                    emotion
                ]["name"]
            )

            emoji = (
                emotion_display[
                    emotion
                ]["emoji"]
            )

        else:

            display_name = emotion

            emoji = "🙂"


        print(
            "Emotion:",
            display_name,

            "| Confidence:",
            round(
                confidence * 100,
                2
            )
        )


        # -----------------------------------------
        # Return result
        # -----------------------------------------

        return jsonify({

            "success": True,

            "face_detected": True,

            "face_count":
                len(faces),

            "faces":
                face_list,

            "emotion":
                display_name,

            "original_emotion":
                emotion,

            "emoji":
                emoji,

            "confidence":
                round(
                    confidence * 100,
                    2
                )

        })


    except Exception as error:

        print(
            "PROCESSING ERROR:",
            error
        )


        return jsonify({

            "success": False,

            "message":
                str(error)

        })


# =========================================================
# RUN SERVER
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )