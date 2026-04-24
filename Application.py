import os
import eel
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from tensorflow.keras.models import load_model
import traceback

# =========================
# CONFIG
# =========================
BASE_PATH = r"D:\Fake-Image-Detection-master"  # change to your path
WEB_FOLDER = os.path.join(BASE_PATH, "web")
MODEL_PATH = os.path.join(BASE_PATH, "models", "fake_image_detector_2.h5")
IMG_SIZE = 96  # MUST match training

# =========================
# INIT
# =========================
eel.init(WEB_FOLDER)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = load_model(MODEL_PATH)
os.makedirs(os.path.join(WEB_FOLDER, "temp"), exist_ok=True)
print("✅ Model loaded successfully")

# =========================
# UPLOAD & ELA
# =========================
@eel.expose
def upload_and_process():
    try:
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        file_path = askopenfilename(parent=root)
        root.destroy()

        if not file_path:
            return {"error": "No file selected"}

        original = Image.open(file_path).convert("RGB")
        temp_path = os.path.join(WEB_FOLDER, "temp", "temp.jpg")
        diff_path = os.path.join(WEB_FOLDER, "temp", "diff.jpg")

        # Save compressed image
        original.save(temp_path, quality=90)
        compressed = Image.open(temp_path)

        # Compute ELA diff
        diff = ImageChops.difference(original, compressed)
        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema]) or 1
        diff = ImageEnhance.Brightness(diff).enhance(255.0 / max_diff)
        diff.save(diff_path)

        return {"status": "Image processed"}

    except Exception as e:
        print("UPLOAD ERROR:", str(e))
        traceback.print_exc()
        return {"error": str(e)}

# =========================
# PREDICTION
# =========================
@eel.expose
def predict_image():
    try:
        img_path = os.path.join(WEB_FOLDER, "temp", "diff.jpg")
        if not os.path.exists(img_path):
            return {"error": "Please upload an image first"}

        img = Image.open(img_path).resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)[0][0]

        if prediction > 0.5:
            label = "FAKE ❌"
            confidence = prediction
        else:
            label = "REAL ✅"
            confidence = 1 - prediction

        return {
            "result": label,
            "confidence": round(float(confidence) * 100, 2)
        }

    except Exception as e:
        print("PREDICTION ERROR:", str(e))
        traceback.print_exc()
        return {"error": str(e)}

# =========================
# START EEL APP
# =========================
eel.start('index.html', size=(1200, 800), block=True)