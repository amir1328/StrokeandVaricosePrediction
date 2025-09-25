# ML Health Predictor - Web Application

A modern web interface for machine learning-powered health predictions, featuring stroke risk assessment and varicose vein classification.

## 🌟 Features

### 🧠 Stroke Risk Prediction
- **Advanced ML Model**: Logistic regression classifier trained on healthcare data
- **Comprehensive Analysis**: Considers demographics, lifestyle, and medical factors
- **Real-time Results**: Instant risk assessment with confidence scores
- **Interactive UI**: User-friendly form with validation and visual feedback

### 👁️ Varicose Vein Classification (Coming Soon)
- **Computer Vision**: Image-based classification using deep learning
- **Easy Upload**: Drag-and-drop image interface
- **Medical Analysis**: Automated detection and severity assessment

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone and navigate to the project**
   ```bash
   cd "d:\manju sri"
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1  # Windows PowerShell
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the stroke model (if not already done)**
   ```bash
   # Place your dataset at data/stroke/healthcare-dataset-stroke-data.csv
   python src/stroke/train.py --config configs/stroke.yaml
   ```

5. **Run the web application**
   ```bash
   python app.py
   ```

6. **Open your browser**
   Navigate to `http://localhost:5000`

## 🎯 Usage

### Stroke Prediction
1. Go to the **Stroke Prediction** page
2. Fill in your health information:
   - Personal details (age, gender, marital status)
   - Lifestyle factors (work type, residence, smoking status)
   - Medical history (hypertension, heart disease)
   - Health metrics (glucose level, BMI)
3. Click **Predict Stroke Risk**
4. View your risk assessment with confidence scores

### Varicose Vein Analysis
1. Go to the **Varicose Veins** page
2. Upload a medical image (JPEG, PNG, WebP)
3. Click **Analyze Image**
4. View classification results (currently in development)

## 🏗️ Architecture

### Backend (Flask)
- **app.py**: Main Flask application with routes and API endpoints
- **Model Loading**: Automatic loading of trained ML models
- **API Endpoints**: RESTful endpoints for predictions and health checks
- **File Handling**: Secure image upload and processing

### Frontend
- **Modern UI**: Bootstrap 5 with custom CSS for responsive design
- **Interactive Forms**: Real-time validation and user feedback
- **Progressive Enhancement**: Works without JavaScript, enhanced with it
- **Accessibility**: WCAG compliant design patterns

### File Structure
```
├── app.py                 # Main Flask application
├── templates/             # HTML templates
│   ├── base.html         # Base template with navigation
│   ├── index.html        # Landing page
│   ├── stroke.html       # Stroke prediction page
│   └── varicose.html     # Varicose vein page
├── static/               # Static assets
│   ├── css/style.css     # Custom styles
│   └── js/main.js        # JavaScript functionality
├── src/                  # ML model source code
├── models/               # Trained models
├── data/                 # Datasets
└── configs/              # Configuration files
```

## 🔧 API Endpoints

### Health Check
```http
GET /api/health
```
Returns application health status and model availability.

### Stroke Prediction
```http
POST /predict_stroke
```
Accepts form data with health parameters and returns risk assessment.

### Varicose Classification
```http
POST /predict_varicose
```
Accepts image upload and returns classification results.

## 🎨 UI Features

### Design Highlights
- **Modern Gradient Design**: Beautiful color schemes and animations
- **Responsive Layout**: Works on desktop, tablet, and mobile
- **Interactive Elements**: Hover effects, smooth transitions
- **Visual Feedback**: Loading states, progress bars, result cards
- **Accessibility**: Screen reader friendly, keyboard navigation

### User Experience
- **Intuitive Navigation**: Clear menu structure and breadcrumbs
- **Form Validation**: Real-time validation with helpful error messages
- **Progress Indicators**: Visual feedback during processing
- **Results Visualization**: Charts, progress bars, and color-coded results

## 🔒 Security Features

- **Input Validation**: Server-side validation for all inputs
- **File Upload Security**: Type checking and size limits
- **CSRF Protection**: Flask secret key for form security
- **Error Handling**: Graceful error handling and user feedback

## 🚧 Development Status

### ✅ Completed
- [x] Flask web application framework
- [x] Stroke prediction interface and API
- [x] Modern responsive UI design
- [x] Image upload interface
- [x] Health monitoring and error handling

### 🔄 In Progress
- [ ] Varicose vein classification model
- [ ] Advanced result visualizations
- [ ] User authentication system

### 📋 Planned Features
- [ ] Model performance metrics dashboard
- [ ] Batch prediction capabilities
- [ ] Export results to PDF
- [ ] Multi-language support
- [ ] Dark mode theme

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## ⚠️ Disclaimer

This application is for educational and research purposes only. The predictions provided should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical decisions.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

If you encounter any issues or have questions:

1. Check the console for error messages
2. Ensure all dependencies are installed
3. Verify that models are trained and available
4. Check the health endpoint: `http://localhost:5000/api/health`

For technical support, please create an issue in the repository with:
- Error messages
- Steps to reproduce
- System information
- Browser and version (for UI issues)
