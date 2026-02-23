import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Get the exact directory where this train_model.py script lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Navigate up one level to the main folder, then into the 'data' folder
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "data"))
DATA_PATH = os.path.join(DATA_DIR, "dataset.csv")

# Save the model exactly in the same folder as this script (backend)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

def create_dummy_data():
    """Generates synthetic data so the project is runnable out-of-the-box."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    data = []
    diseases = {
        "Common Cold": ["cough", "runny nose", "fatigue"],
        "Flu": ["fever", "cough", "fatigue", "body ache"],
        "Migraine": ["severe headache", "vomiting", "sensitivity to light"],
        "Asthma": ["breathing difficulty", "wheezing", "chest tightness"],
        "Heart Attack": ["chest pain", "sweating", "shortness of breath"] 
    }
    
    # Generate 500 samples
    for _ in range(500):
        disease = np.random.choice(list(diseases.keys()))
        symptoms = diseases[disease]
        
        all_symptoms = ["cough", "runny nose", "fatigue", "fever", "body ache", 
                        "severe headache", "vomiting", "sensitivity to light", 
                        "breathing difficulty", "wheezing", "chest tightness", 
                        "chest pain", "sweating", "shortness of breath", "nausea"]
        
        patient_symptoms = list(set(symptoms + list(np.random.choice(all_symptoms, 2))))
        
        # Binary encoding
        row = {symp: 1 if symp in patient_symptoms else 0 for symp in all_symptoms}
        row['age'] = np.random.randint(18, 80)
        row['gender'] = np.random.choice([0, 1]) 
        row['disease'] = disease
        data.append(row)
        
    df = pd.DataFrame(data)
    df.to_csv(DATA_PATH, index=False)
    print(f"✅ Dummy dataset successfully generated at: {DATA_PATH}")

def train_and_evaluate():
    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Generating dummy data...")
        create_dummy_data()
        
    df = pd.read_csv(DATA_PATH)
    
    X = df.drop(columns=['disease'])
    y = df['disease']
    feature_names = list(X.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("🧠 Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    
    print("\n--- 📊 Model Evaluation ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    
    model_data = {
        "model": clf,
        "features": feature_names,
        "classes": clf.classes_
    }
    
    joblib.dump(model_data, MODEL_PATH)
    print(f"\n✅ Model saved successfully to: {MODEL_PATH}")

if __name__ == "__main__":
    train_and_evaluate()