import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    """Load and preprocess the ECG arrhythmia dataset"""
    try:
        # Load the dataset
        df = pd.read_csv('Data/arrhythmia.csv', header=None)
        print(f"Dataset loaded successfully. Shape: {df.shape}")
        
        # Replace '?' with NaN
        df = df.replace('?', np.NaN)
        
        # Drop column 13 (has too many missing values)
        if 13 in df.columns:
            df.drop(columns=13, inplace=True)
        
        # Separate features and target
        target = df.iloc[:, -1]  # Last column is the target
        features = df.iloc[:, :-1]  # All columns except the last one
        
        # Impute missing values
        imputer = SimpleImputer(strategy='mean')
        features_imputed = pd.DataFrame(imputer.fit_transform(features))
        
        # Create column names
        feature_names = [
            "Age", "Sex", "Height", "Weight", "QRS_Dur", "P-R_Int", "Q-T_Int", "T_Int", "P_Int", 
            "QRS", "T", "P", "J", "Heart_Rate", "Q_Wave", "R_Wave", "S_Wave", "R'_Wave", "S'_Wave",
            "Int_Def", "Rag_R_Nom", "Diph_R_Nom", "Rag_P_Nom", "Diph_P_Nom", "Rag_T_Nom", "Diph_T_Nom"
        ]
        
        # Add ECG lead measurements (simplified naming)
        for lead in ['DII', 'DIII', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']:
            for i in range(12):
                feature_names.append(f"{lead}_{i:02d}")
        
        # Add remaining features
        remaining_count = features_imputed.shape[1] - len(feature_names)
        for i in range(remaining_count):
            feature_names.append(f"Feature_{len(feature_names) + i}")
        
        features_imputed.columns = feature_names[:features_imputed.shape[1]]
        
        # Handle outliers in height and weight
        features_imputed['Height'] = features_imputed['Height'].replace(608, 108)
        features_imputed['Height'] = features_imputed['Height'].replace(780, 180)
        
        return features_imputed, target, imputer
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None

def train_models(X, y):
    """Train multiple models and select the best one"""
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        'LogisticRegression': LogisticRegression(solver='saga', random_state=42, max_iter=1000)
    }
    
    best_model = None
    best_score = 0
    best_model_name = ""
    
    print("Training models...")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_score = accuracy_score(y_train, model.predict(X_train_scaled))
        test_score = accuracy_score(y_test, model.predict(X_test_scaled))
        
        print(f"{name} - Train Accuracy: {train_score:.4f}, Test Accuracy: {test_score:.4f}")
        
        if test_score > best_score:
            best_score = test_score
            best_model = model
            best_model_name = name
    
    print(f"\nBest Model: {best_model_name} with Test Accuracy: {best_score:.4f}")
    
    return best_model, scaler, X_test_scaled, y_test

def save_model(model, scaler, imputer):
    """Save the trained model and preprocessors"""
    model_data = {
        'model': model,
        'scaler': scaler,
        'imputer': imputer
    }
    
    with open('ecg_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("Model saved successfully as 'ecg_model.pkl'")

def main():
    """Main training pipeline"""
    print("ECG Arrhythmia Classification Model Training")
    print("=" * 50)
    
    # Load and preprocess data
    X, y, imputer = load_and_preprocess_data()
    
    if X is None:
        print("Failed to load data. Please check if 'Data/arrhythmia.csv' exists.")
        return
    
    print(f"Data preprocessed successfully. Features: {X.shape[1]}, Samples: {X.shape[0]}")
    print(f"Classes: {sorted(y.unique())}")
    
    # Train models
    best_model, scaler, X_test, y_test = train_models(X, y)
    
    # Save the model
    save_model(best_model, scaler, imputer)
    
    # Final evaluation
    y_pred = best_model.predict(X_test)
    print("\nFinal Model Performance:")
    print("=" * 30)
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    print("\nModel training completed successfully!")
    print("You can now run the Flask app with: python app.py")

if __name__ == "__main__":
    main()
