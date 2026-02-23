import os
import joblib
import numpy as np
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

def check_emergency(symptoms_list, custom_symptoms):
    all_symp = " ".join(symptoms_list).lower() + " " + custom_symptoms.lower()
    if "chest pain" in all_symp and "sweating" in all_symp: return True
    if "breathing difficulty" in all_symp or "shortness of breath" in all_symp: return True
    if "severe headache" in all_symp and "vomiting" in all_symp: return True
    return False

def predict_disease(symptoms_list, custom_symptoms, age, gender):
    if check_emergency(symptoms_list, custom_symptoms):
        return {"status": "EMERGENCY", "message": "Seek immediate medical attention or call emergency services."}
        
    if not os.path.exists(MODEL_PATH):
        return {"status": "ERROR", "message": f"Model not found at {MODEL_PATH}."}
        
    model_data = joblib.load(MODEL_PATH)
    clf = model_data['model']
    features = model_data['features']
    classes = model_data['classes']
    
    input_vector = {feature: 0 for feature in features}
    
    for symptom in symptoms_list:
        if symptom.lower() in input_vector:
            input_vector[symptom.lower()] = 1
            
    if custom_symptoms:
        custom_lower = custom_symptoms.lower()
        for feature in features:
            if feature.lower() in custom_lower:
                input_vector[feature] = 1
            
    if 'age' in input_vector: input_vector['age'] = age
    if 'gender' in input_vector: input_vector['gender'] = 1 if gender.lower() == 'male' else 0
        
    X_input = [list(input_vector.values())]
    probabilities = clf.predict_proba(X_input)[0]
    top_3_idx = np.argsort(probabilities)[-3:][::-1]
    
    top_diseases = []
    highest_prob = 0
    for idx in top_3_idx:
        prob_percent = probabilities[idx] * 100
        if prob_percent > highest_prob: highest_prob = prob_percent
        top_diseases.append({"disease": classes[idx], "probability": round(prob_percent, 2)})
        
    if highest_prob > 70:
        risk_level = "High"
        suggestion = "Seek immediate medical consultation to prevent complications."
    elif highest_prob >= 40:
        risk_level = "Medium"
        suggestion = "Schedule an appointment with a general physician soon."
    else:
        risk_level = "Low"
        suggestion = "Visit nearby medical shop and monitor symptoms."
        
    if age > 60:
        risk_level = "High" if risk_level != "Low" else "Medium"
        suggestion = "🚨 CRITICAL: Patient is over 60 years old. Due to age factors, please reach out to a doctor immediately."
        
    return {"status": "SUCCESS", "predictions": top_diseases, "risk_level": risk_level, "suggestion": suggestion}

def get_ollama_explanation(symptoms, custom_symptoms, predictions, risk):
    pred_str = ", ".join([f"{p['disease']} ({p['probability']}%)" for p in predictions])
    all_symp_str = ", ".join(symptoms)
    if custom_symptoms: all_symp_str += f", and user noted: {custom_symptoms}"
    
    prompt = f"""You are an expert medical AI. 
    Symptoms: {all_symp_str}
    Predicted: {pred_str}
    Risk: {risk}

    Provide a highly concise, professional overview. Keep it brief to generate quickly:
    1. Disease Overview: What is it?
    2. Symptom Breakdown: Why are they happening?
    3. Nutritional Links: Any vitamin/mineral factors?
    4. Diet Modifications: Quick food suggestions.
    """
    
    try:
        # Increased timeout to 120 seconds to give your PC more time to think
        response = requests.post(
            "http://127.0.0.1:11434/api/generate",
            json={"model": "mistral", "prompt": prompt, "stream": False},
            timeout=120 
        )
        response.raise_for_status()
        return response.json()['response']
    except requests.exceptions.ConnectionError:
        return "❌ OLLAMA CONNECTION ERROR: Is Ollama running? Open your terminal and type `ollama run mistral`."
    except requests.exceptions.ReadTimeout:
        return "⏳ OLLAMA TIMEOUT: The AI took too long to think (over 2 minutes). Your computer is processing it slowly. Try selecting fewer symptoms."
    except Exception as e:
        return f"⚠️ OLLAMA UNEXPECTED ERROR: {str(e)}"