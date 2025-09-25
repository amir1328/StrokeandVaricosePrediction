# ML Health Predictor 🏥

Advanced machine learning models for health predictions with a modern web interface.

## 🌟 Features

- **🧠 Stroke Risk Prediction**: Tabular binary classifier using healthcare data
- **👁️ Varicose Vein Classification**: Image classifier (in development)
- **🌐 Web Application**: Modern, responsive web interface
- **📊 Real-time Results**: Instant predictions with confidence scores

## 🚀 Quick Start

### Web Application (Recommended)
```bash
# 1. Setup environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train stroke model (if needed)
python src/stroke/train.py --config configs/stroke.yaml

# 4. Run web app
python app.py

# 5. Open browser to http://localhost:5000
```

### Command Line Usage
```bash
# Train model
python src/stroke/train.py --config configs/stroke.yaml

# Make prediction
python src/stroke/predict.py --model_dir models/stroke --input_json sample_row.json
```

## 📁 Project Structure

```
├── app.py                 # 🌐 Web application (Flask)
├── templates/             # 🎨 HTML templates
├── static/               # 📁 CSS, JS, images
├── src/                  # 🤖 ML model source code
├── models/               # 💾 Trained models
├── data/                 # 📊 Datasets
├── configs/              # ⚙️ Configuration files
└── WEB_README.md         # 📖 Detailed web app documentation
```

## 🎯 Usage

### Web Interface
1. **Home Page**: Overview and navigation
2. **Stroke Prediction**: Interactive form for risk assessment
3. **Varicose Analysis**: Image upload for classification (coming soon)

### Data Requirements
- Place stroke dataset at: `data/stroke/healthcare-dataset-stroke-data.csv`
- Update config if using different path: `configs/stroke.yaml`

## 🔧 Technical Details

- **Backend**: Flask web framework
- **ML**: scikit-learn Pipeline + Logistic Regression
- **Frontend**: Bootstrap 5, modern CSS/JS
- **Models**: Joblib serialization for persistence

## 📖 Documentation

- **WEB_README.md**: Comprehensive web application guide
- **configs/**: Model configuration files
- **src/**: Source code documentation

## ⚠️ Important Notes

- Web app provides user-friendly interface for predictions
- Command line tools available for batch processing
- Models require training before use
- Results are for educational purposes only

## 🆘 Quick Troubleshooting

1. **Model not found**: Train the stroke model first
2. **Web app won't start**: Check if port 5000 is available
3. **Prediction errors**: Verify all form fields are filled
4. **Health check**: Visit `/api/health` endpoint

For detailed setup and usage instructions, see **WEB_README.md**.
