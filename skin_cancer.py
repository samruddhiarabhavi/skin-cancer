# app.py
import os
import io
import traceback
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import torch
from torchvision import transforms, models
from PIL import Image
import numpy as np
import pandas as pd
import joblib  # for sklearn model loading

# Config
UPLOAD_FOLDER = "static/uploads"
MODEL_FOLDER = "models"
ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "bmp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --- Load PyTorch image model if available ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image_model = None
image_model_classes = ["akiec","bcc","bkl","df","mel","nv","vasc"]  # modify if needed

try:
    resnet_path = os.path.join(MODEL_FOLDER, r"C:\Users\HP\skin cancer\models\skin_cancer_resnet18.pth")
    if os.path.exists(resnet_path):
        model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, len(image_model_classes))
        model.load_state_dict(torch.load(resnet_path, map_location=device))
        model.to(device)
        model.eval()
        image_model = model
        print("Loaded PyTorch image model.")
    else:
        print("No PyTorch model found at", resnet_path)
except Exception as e:
    print("Error loading image model:", e)
    traceback.print_exc()

# --- Load sklearn/tabular model if available (for CSV / manual input) ---
tabular_model = None
tabular_model_path = os.path.join(MODEL_FOLDER, "skin_cancer_model.pkl")  # or .joblib
if os.path.exists(tabular_model_path):
    try:
        tabular_model = joblib.load(tabular_model_path)
        print("Loaded tabular/sklearn model from", tabular_model_path)
    except Exception as e:
        print("Error loading tabular model:", e)

# --- Image transforms (match training) ---
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXT

def predict_image_pytorch(image_bytes):
    if image_model is None:
        return {"error": "Image model not available on server."}
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inp = image_transforms(image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = image_model(inp)
            probs = torch.nn.functional.softmax(outputs, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            class_name = image_model_classes[pred_idx]
            confidence = float(probs[pred_idx])
        return {"class": class_name, "confidence": confidence, "all_probs": dict(zip(image_model_classes, probs.tolist()))}
    except Exception as e:
        return {"error": str(e)}

@app.route("/")
def index():
    return render_template("skin_cancer.html")

@app.route("/predict_image", methods=["POST"])
def predict_image():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No file part"}), 400
        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "No selected file"}), 400
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            saved_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(saved_path)
            with open(saved_path, "rb") as f:
                bytes_data = f.read()
            result = predict_image_pytorch(bytes_data)
            result["saved_path"] = saved_path
            return jsonify(result)
        else:
            return jsonify({"error": "Unsupported file type"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/predict_manual", methods=["POST"])
def predict_manual():
    """
    Receives manual structural/tabular data from the front-end (form).
    Expects JSON fields or form data. You must adapt the features order to match your trained sklearn model.
    """
    if tabular_model is None:
        return jsonify({"error": "Tabular model not available on server. Add models/skin_cancer_model.pkl"}), 400
    try:
        # example: collect fields by name - adapt these to match your model's expected features
        # We'll collect all posted fields and sort them alphabetically to create a feature vector.
        data = request.form.to_dict()
        # For numeric conversion; if missing, default 0
        df = pd.DataFrame([data])
        # convert columns to numeric when possible
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='ignore')
        # Ensure the column ordering matches your training columns (you'll likely need to specify)
        # Here we assume model was trained on whatever columns are present in the uploaded CSV or manual form.
        preds = tabular_model.predict(df)
        probs = None
        try:
            probs = tabular_model.predict_proba(df).tolist()
        except:
            probs = None
        return jsonify({"prediction": preds[0].tolist() if hasattr(preds[0], 'tolist') else str(preds[0]), "proba": probs})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/predict_csv", methods=["POST"])
def predict_csv():
    """
    Accepts a CSV file upload and returns predictions for every row using the sklearn model.
    CSV must contain the same feature columns used during model training.
    """
    if tabular_model is None:
        return jsonify({"error": "Tabular model not available on server. Add models/skin_cancer_model.pkl"}), 400
    try:
        if "csvfile" not in request.files:
            return jsonify({"error": "No CSV uploaded"}), 400
        f = request.files["csvfile"]
        if f.filename == "":
            return jsonify({"error": "No selected csv file"}), 400
        df = pd.read_csv(f)
        # Ensure df has the same columns your model expects. You may need preprocessing here.
        preds = tabular_model.predict(df)
        result = []
        proba = None
        try:
            proba = tabular_model.predict_proba(df)
        except:
            proba = None
        for i, p in enumerate(preds):
            row = {"index": int(i), "prediction": str(p)}
            if proba is not None:
                row["proba"] = proba[i].tolist()
            result.append(row)
        return jsonify({"predictions": result})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# Serve uploaded files (image preview)
@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    app.run(debug=True)
