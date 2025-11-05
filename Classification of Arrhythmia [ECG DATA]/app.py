from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Class names for arrhythmia types
class_names = [
    "Normal", 
    "Ischemic changes (CAD)", 
    "Old Anterior Myocardial Infraction",
    "Old Inferior Myocardial Infraction",
    "Sinus tachycardy", 
    "Sinus bradycardy", 
    "Ventricular Premature Contraction (PVC)",
    "Supraventricular Premature Contraction",
    "Left Bundle branch block",
    "Right bundle branch block",
    "1st Degree AtrioVentricular block",
    "2nd Degree AV block",
    "3rd Degree AV block",
    "Left Ventricle hypertrophy",
    "Atrial Fibrillation or Flutter",
    "Others"
]

# Load trained model
def load_trained_model():
    """Load the trained model and preprocessors"""
    try:
        with open('ecg_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data['model'], model_data['scaler'], model_data['imputer']
    except FileNotFoundError:
        print("Trained model not found. Using demo model...")
        return create_demo_model()

def create_demo_model():
    """Create a demo model for prediction"""
    # This is a simplified model for demonstration
    # In production, you would load the actual trained model
    model = LogisticRegression(solver='saga', random_state=0, max_iter=1000)
    scaler = StandardScaler()
    imputer = None
    
    # Create dummy training data with correct feature count (278 features)
    np.random.seed(42)
    X_dummy = np.random.randn(100, 278)
    y_dummy = np.random.randint(1, 11, 100)  # Classes 1-10
    
    X_scaled = scaler.fit_transform(X_dummy)
    model.fit(X_scaled, y_dummy)
    
    return model, scaler, imputer

# Initialize model and scaler
model, scaler, imputer = load_trained_model()

def preprocess_input(form_data):
    """Convert form input to model-ready format"""
    # Extract basic features from form
    basic_features = [
        float(form_data.get('age', 50)),
        float(form_data.get('sex', 0)),
        float(form_data.get('height', 170)),
        float(form_data.get('weight', 70)),
        float(form_data.get('qrs_dur', 90)),
        float(form_data.get('pr_int', 160)),
        float(form_data.get('qt_int', 400)),
        float(form_data.get('t_int', 180)),
        float(form_data.get('p_int', 100)),
        float(form_data.get('qrs', 0)),
        float(form_data.get('t', 0)),
        float(form_data.get('p', 0)),
        float(form_data.get('j', 0)),
        float(form_data.get('heart_rate', 75))
    ]
    
    # For demonstration, we'll pad with average values for remaining features
    # In a real implementation, you'd collect all 278 ECG measurements
    remaining_features = [0.0] * (278 - len(basic_features))
    
    # Combine all features
    all_features = basic_features + remaining_features
    
    return np.array(all_features).reshape(1, -1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/statistics')
def statistics():
    """Display statistical analysis of the dataset"""
    try:
        # Load dataset for statistics
        df = pd.read_csv('Data/arrhythmia.csv', header=None)
        
        # Calculate basic statistics
        stats_data = {
            'total_patients': df.shape[0],
            'total_features': df.shape[1],
            'age_stats': {
                'mean': round(df.iloc[:, 0].mean(), 1),
                'median': round(df.iloc[:, 0].median(), 1),
                'mode': int(df.iloc[:, 0].mode().values[0]),
                'min': int(df.iloc[:, 0].min()),
                'max': int(df.iloc[:, 0].max())
            },
            'gender_distribution': {
                'male': int(sum(df.iloc[:, 1] == 1)),
                'female': int(sum(df.iloc[:, 1] == 0))
            },
            'class_distribution': df.iloc[:, -1].value_counts().to_dict()
        }
        
        return render_template('statistics.html', stats=stats_data)
    except Exception as e:
        return jsonify({'error': f'Statistics calculation failed: {str(e)}'}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        form_data = request.form.to_dict()
        
        # Preprocess input
        input_features = preprocess_input(form_data)
        
        # Scale features
        input_scaled = scaler.transform(input_features)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # Get class name
        if 1 <= prediction <= len(class_names):
            predicted_class = class_names[prediction - 1]
        else:
            predicted_class = "Unknown"
        
        # Get confidence
        confidence = max(prediction_proba) * 100
        
        # Prepare response
        result = {
            'prediction': predicted_class,
            'confidence': round(confidence, 2),
            'class_number': int(prediction),
            'recommendations': get_recommendations(prediction)
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

def get_recommendations(prediction):
    """Get medical recommendations based on prediction"""
    recommendations = {
        1: "Normal ECG. Continue regular health checkups.",
        2: "Ischemic changes detected. Consult a cardiologist immediately.",
        3: "Old Anterior MI detected. Regular cardiac monitoring required.",
        4: "Old Inferior MI detected. Follow up with cardiology.",
        5: "Sinus tachycardia. Monitor heart rate and stress levels.",
        6: "Sinus bradycardia. Consider pacemaker evaluation if symptomatic.",
        7: "PVC detected. Lifestyle modifications may help.",
        8: "Supraventricular arrhythmia. Cardiac evaluation recommended.",
        9: "Left bundle branch block. Comprehensive cardiac assessment needed.",
        10: "Right bundle branch block. Monitor for progression."
    }
    
    return recommendations.get(prediction, "Consult with a healthcare professional for proper evaluation.")

if __name__ == '__main__':
    app.run(debug=True, port=5000)
