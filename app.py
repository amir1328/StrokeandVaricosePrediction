from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import os
import json
import pandas as pd
import joblib
import numpy as np
from werkzeug.utils import secure_filename
import cv2
from PIL import Image
import io
import base64
import torch
import torchvision
import albumentations as A
from albumentations.pytorch import ToTensorV2

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for models
stroke_model = None
stroke_preprocessor = None
varicose_model = None
varicose_transform = None
device = None

def load_stroke_model():
    """Load the stroke prediction model if it exists"""
    global stroke_model, stroke_preprocessor
    try:
        model_path = 'models/stroke'
        if os.path.exists(f'{model_path}/model.joblib'):
            stroke_model = joblib.load(f'{model_path}/model.joblib')
            print("Stroke model loaded successfully")
            # The model is a complete pipeline, no separate preprocessor needed
            stroke_preprocessor = None
        elif os.path.exists(f'{model_path}/preprocessor.joblib'):
            stroke_preprocessor = joblib.load(f'{model_path}/preprocessor.joblib')
            print("Stroke preprocessor loaded successfully")
    except Exception as e:
        print(f"Error loading stroke model: {e}")

def build_varicose_model(arch: str = "resnet18") -> torch.nn.Module:
    """Build the varicose vein model architecture"""
    model = getattr(torchvision.models, arch)(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, 1)
    return model

def build_varicose_transform(img_size: int = 224) -> A.Compose:
    """Build the image transformation pipeline"""
    return A.Compose([
        A.LongestMaxSize(img_size),
        A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_CONSTANT),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def load_varicose_model():
    """Load the varicose vein classification model if it exists"""
    global varicose_model, varicose_transform, device
    try:
        model_path = 'models/veins/best.pt'
        if os.path.exists(model_path):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            varicose_model = build_varicose_model("resnet18")
            varicose_model.load_state_dict(torch.load(model_path, map_location=device))
            varicose_model.to(device).eval()
            varicose_transform = build_varicose_transform(224)
            print("Varicose vein model loaded successfully")
        else:
            print("Varicose vein model not found")
    except Exception as e:
        print(f"Error loading varicose model: {e}")

@app.route('/')
def index():
    """Main landing page"""
    return render_template('index.html')

@app.route('/stroke')
def stroke_page():
    """Stroke prediction page"""
    return render_template('stroke.html')

@app.route('/varicose')
def varicose_page():
    """Varicose vein classification page"""
    return render_template('varicose.html')

@app.route('/predict_stroke', methods=['POST'])
def predict_stroke():
    """Handle stroke prediction requests"""
    try:
        if stroke_model is None:
            return jsonify({
                'error': 'Stroke model not loaded. Please train the model first.',
                'success': False
            })
        
        # Get form data
        data = {
            'id': 0,  # Add dummy id column expected by the model
            'gender': request.form.get('gender'),
            'age': float(request.form.get('age', 0)),
            'hypertension': int(request.form.get('hypertension', 0)),
            'heart_disease': int(request.form.get('heart_disease', 0)),
            'ever_married': request.form.get('ever_married'),
            'work_type': request.form.get('work_type'),
            'Residence_type': request.form.get('residence_type'),
            'avg_glucose_level': float(request.form.get('avg_glucose_level', 0)),
            'bmi': float(request.form.get('bmi', 0)),
            'smoking_status': request.form.get('smoking_status')
        }
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Make prediction using the complete pipeline
        prediction = stroke_model.predict(df)[0]
        probability = stroke_model.predict_proba(df)[0]
        
        result = {
            'prediction': int(prediction),
            'probability': {
                'no_stroke': float(probability[0]),
                'stroke': float(probability[1])
            },
            'risk_level': 'High' if probability[1] > 0.7 else 'Medium' if probability[1] > 0.3 else 'Low',
            'success': True
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': f'Prediction error: {str(e)}',
            'success': False
        })

@app.route('/predict_varicose', methods=['POST'])
def predict_varicose():
    """Handle varicose vein classification requests"""
    try:
        if varicose_model is None:
            return jsonify({
                'error': 'Varicose vein model not loaded. Please check model files.',
                'success': False
            })
            
        if 'image' not in request.files:
            return jsonify({
                'error': 'No image file provided',
                'success': False
            })
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({
                'error': 'No image file selected',
                'success': False
            })
        
        # Read and process the image
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({
                'error': 'Invalid image file',
                'success': False
            })
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply transformations
        tensor = varicose_transform(image=img)["image"].unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            prob = torch.sigmoid(varicose_model(tensor).squeeze(1)).item()
        
        prediction = int(prob >= 0.5)
        label_map = {"0": "negative", "1": "positive"}
        
        result = {
            'prediction': label_map[str(prediction)],
            'confidence': float(prob if prediction == 1 else 1 - prob),
            'probability_positive': float(prob),
            'probability_negative': float(1 - prob),
            'success': True
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': f'Classification error: {str(e)}',
            'success': False
        })

@app.route('/train_model', methods=['POST'])
def train_model():
    """Trigger model training"""
    try:
        model_type = request.form.get('model_type', 'stroke')
        
        if model_type == 'stroke':
            # This would trigger the training script
            # For now, just return a success message
            return jsonify({
                'message': 'Stroke model training initiated. Check console for progress.',
                'success': True
            })
        else:
            return jsonify({
                'error': 'Invalid model type',
                'success': False
            })
            
    except Exception as e:
        return jsonify({
            'error': f'Training error: {str(e)}',
            'success': False
        })

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'stroke_model_loaded': stroke_model is not None,
        'varicose_model_loaded': varicose_model is not None
    })

if __name__ == '__main__':
    # Load models on startup
    load_stroke_model()
    load_varicose_model()
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
