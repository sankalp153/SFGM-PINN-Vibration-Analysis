from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import joblib
import numpy as np
import os
import sys

# Ensure the models folder is in the path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from models.networks import PINN

app = Flask(__name__)
CORS(app)

# Load resources globally
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models/trained/pinn_model.pth")
ENCODER_PATH = os.path.join(os.path.dirname(__file__), "models/trained/encoder.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "models/trained/scaler.pkl")

model = None
encoder = None
scaler = None

def load_resources():
    global model, encoder, scaler
    try:
        encoder = joblib.load(ENCODER_PATH)
        scaler = joblib.load(SCALER_PATH)
        
        # Determine input dim dynamically from a dummy transform
        dummy_cat = encoder.transform([["SSSS", 101]])
        dummy_num = scaler.transform([[0, 0, 0, 0]])
        input_dim = dummy_cat.shape[1] + dummy_num.shape[1]
        
        model = PINN(input_dim)
        model.load_state_dict(torch.load(MODEL_PATH))
        model.eval()
        print("Model and transformers loaded successfully.")
    except Exception as e:
        print(f"Warning: Could not load model/transformers. Ensure you have trained the model first. Error: {e}")

load_resources()

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "service": "SFGM-PINN API"})

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or encoder is None or scaler is None:
        return jsonify({"status": "error", "message": "Model is not loaded. Train the model first."}), 500

    try:
        data = request.json
        # Extract inputs
        bc = data.get('boundary_condition')
        cfg = data.get('configuration')
        num_features = [[
            float(data.get('vfi')),
            float(data.get('pvf')),
            float(data.get('pdf')),
            float(data.get('cutout_radius'))
        ]]
        
        # Preprocess
        cat_features = encoder.transform([[bc, cfg]])
        scaled_nums = scaler.transform(num_features)
        
        X = np.hstack((cat_features, scaled_nums))
        X_tensor = torch.FloatTensor(X)
        
        # Predict
        with torch.no_grad():
            prediction = model(X_tensor).item()
            
        return jsonify({
            "prediction": {"ndfp": round(prediction, 6)},
            "model": "PINN Parameter-Space",
            "status": "success"
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)