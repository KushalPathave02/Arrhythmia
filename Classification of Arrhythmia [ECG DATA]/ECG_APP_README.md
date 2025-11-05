# ECG Arrhythmia Classification Web Application

## Overview
A modern web application for classifying cardiac arrhythmias from ECG parameters using machine learning. This application provides an intuitive interface for healthcare professionals and researchers to analyze ECG data and get AI-powered predictions.

## Features

### 🎨 Modern UI/UX
- **Responsive Design**: Works perfectly on desktop, tablet, and mobile devices
- **Medical Theme**: Professional healthcare-focused design
- **Real-time Validation**: Input validation with visual feedback
- **Animated Elements**: Smooth transitions and medical-themed animations

### 🧠 AI-Powered Analysis
- **Machine Learning Models**: Random Forest and Logistic Regression
- **Multi-class Classification**: Detects 16 different arrhythmia types
- **Confidence Scoring**: Provides prediction confidence levels
- **Medical Recommendations**: AI-generated clinical suggestions

### 📊 Arrhythmia Types Detected
1. **Normal** - Healthy cardiac rhythm
2. **Ischemic changes (CAD)** - Coronary artery disease indicators
3. **Old Anterior Myocardial Infraction** - Previous heart attack damage
4. **Old Inferior Myocardial Infraction** - Lower heart wall damage
5. **Sinus tachycardy** - Fast heart rate
6. **Sinus bradycardy** - Slow heart rate
7. **Ventricular Premature Contraction (PVC)** - Extra heartbeats
8. **Supraventricular Premature Contraction** - Upper chamber irregularities
9. **Left Bundle branch block** - Electrical conduction delay
10. **Right bundle branch block** - Right-side conduction issues
11. **1st Degree AtrioVentricular block** - Mild conduction delay
12. **2nd Degree AV block** - Moderate conduction problems
13. **3rd Degree AV block** - Complete heart block
14. **Left Ventricle hypertrophy** - Enlarged left ventricle
15. **Atrial Fibrillation or Flutter** - Irregular atrial rhythm
16. **Others** - Miscellaneous arrhythmias

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the Model (Optional)
If you want to train the model with actual data:
```bash
python train_model.py
```

### Step 3: Run the Application
```bash
python app.py
```

### Step 4: Access the Application
Open your web browser and navigate to:
```
http://localhost:5000
```

## Usage Guide

### Input Parameters

#### Patient Information
- **Age**: Patient age in years (0-120)
- **Sex**: Male (1) or Female (0)
- **Height**: Patient height in centimeters (100-250)
- **Weight**: Patient weight in kilograms (30-200)
- **Heart Rate**: Beats per minute (30-200)

#### ECG Measurements
- **QRS Duration**: Duration of QRS complex in milliseconds (50-200)
- **P-R Interval**: Time from P wave to QRS complex (80-300)
- **Q-T Interval**: Total ventricular depolarization time (300-600)
- **T Interval**: T wave duration (100-300)
- **P Interval**: P wave duration (50-200)

#### Wave Amplitudes
- **QRS Amplitude**: QRS complex amplitude (-100 to 100)
- **T Wave Amplitude**: T wave height (-50 to 50)
- **P Wave Amplitude**: P wave height (-50 to 50)
- **J Point Amplitude**: J point elevation/depression (-50 to 50)

### Getting Predictions

1. **Fill the Form**: Enter patient information and ECG measurements
2. **Validate Inputs**: Ensure all values are within normal ranges
3. **Analyze**: Click "Analyze ECG Pattern" button
4. **Review Results**: Check the classification, confidence, and recommendations

### Understanding Results

#### Classification
- Shows the predicted arrhythmia type
- Color-coded by severity (Green: Normal, Yellow: Warning, Red: Critical)

#### Confidence Score
- Percentage indicating model certainty
- Higher scores indicate more reliable predictions

#### Medical Recommendations
- AI-generated clinical suggestions
- Always consult healthcare professionals for actual diagnosis

## Technical Architecture

### Backend (Flask)
- **Framework**: Flask web framework
- **Models**: Scikit-learn machine learning models
- **Preprocessing**: StandardScaler for feature normalization
- **Data Handling**: Pandas for data manipulation

### Frontend (HTML/CSS/JavaScript)
- **Styling**: TailwindCSS for modern UI
- **Icons**: Font Awesome for medical icons
- **Interactions**: Vanilla JavaScript for form handling
- **Animations**: CSS animations for smooth transitions

### Machine Learning Pipeline
1. **Data Loading**: Load ECG dataset from CSV
2. **Preprocessing**: Handle missing values, normalize features
3. **Training**: Train multiple models and select best performer
4. **Evaluation**: Cross-validation and performance metrics
5. **Deployment**: Pickle serialization for model persistence

## File Structure
```
ECG Arrhythmia Classification/
├── app.py                 # Flask web application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── ecg_model.pkl         # Trained model (generated)
├── templates/
│   └── index.html        # Web interface
├── Data/
│   └── arrhythmia.csv    # ECG dataset
└── ECG_APP_README.md     # This file
```

## Model Performance

### Training Metrics
- **Dataset**: UCI Arrhythmia Dataset (452 samples, 279 features)
- **Classes**: 16 different arrhythmia types
- **Validation**: 80/20 train-test split
- **Preprocessing**: Missing value imputation, feature scaling

### Expected Performance
- **Accuracy**: ~78-85% (varies by model)
- **Best Model**: Random Forest or Logistic Regression
- **Cross-validation**: Stratified sampling for balanced evaluation

## Medical Disclaimer

⚠️ **IMPORTANT MEDICAL DISCLAIMER**

This application is designed for **educational and research purposes only**. It should NOT be used as a substitute for professional medical diagnosis or treatment.

### Key Points:
- **Not FDA Approved**: This tool is not approved for clinical use
- **Educational Only**: Intended for learning and research
- **Consult Professionals**: Always seek qualified medical advice
- **No Liability**: Authors assume no responsibility for medical decisions

### Proper Use:
- Use for educational demonstrations
- Research and development purposes
- Training healthcare students
- Prototype development for clinical tools

## Troubleshooting

### Common Issues

#### Model Not Found Error
```bash
FileNotFoundError: ecg_model.pkl
```
**Solution**: Run `python train_model.py` to train the model first.

#### Import Errors
```bash
ModuleNotFoundError: No module named 'flask'
```
**Solution**: Install dependencies with `pip install -r requirements.txt`

#### Data Loading Issues
```bash
FileNotFoundError: Data/arrhythmia.csv
```
**Solution**: Ensure the dataset is in the correct Data/ directory.

#### Port Already in Use
```bash
OSError: [Errno 48] Address already in use
```
**Solution**: Change port in app.py or kill existing process.

## Development

### Adding New Features
1. **New Input Fields**: Add to HTML form and update preprocessing
2. **Additional Models**: Extend train_model.py with new algorithms
3. **Enhanced UI**: Modify templates/index.html and CSS
4. **API Endpoints**: Add new routes in app.py

### Model Improvements
- **Feature Engineering**: Add domain-specific ECG features
- **Ensemble Methods**: Combine multiple model predictions
- **Deep Learning**: Implement neural networks for better accuracy
- **Real-time Processing**: Add streaming ECG analysis

## Contributing

### Guidelines
1. Fork the repository
2. Create feature branch
3. Add comprehensive tests
4. Update documentation
5. Submit pull request

### Code Standards
- Follow PEP 8 for Python code
- Add docstrings for all functions
- Include type hints where appropriate
- Write unit tests for new features

## License

This project is licensed under the MIT License - see the original project license for details.

## Acknowledgments

- **UCI Machine Learning Repository** for the Arrhythmia dataset
- **Scikit-learn** for machine learning algorithms
- **Flask** for web framework
- **TailwindCSS** for modern UI components

## Support

For technical support or questions:
1. Check the troubleshooting section
2. Review the code documentation
3. Open an issue in the repository
4. Contact the development team

---

**Remember: This tool is for educational purposes only. Always consult qualified healthcare professionals for medical diagnosis and treatment.**
