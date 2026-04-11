# PREDICTION MODULE
# This file loads the trained model and makes predictions

import pickle
import numpy as np
from src.preprocessing import clean_text


def load_model_and_vectorizer():
    """
    Load trained model and vectorizer from disk
    """
    
    try:
        with open('models/sentiment_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('models/vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        
        return model, vectorizer
    
    except FileNotFoundError:
        print("Error: Model files not found! Run: python src/train_model.py")
        return None, None


def predict_sentiment(text, model, vectorizer):
    """
    Predict sentiment of user review
    
    Steps:
    1. Clean text
    2. Convert text to numbers
    3. Predict sentiment
    4. Get confidence score
    """
    
    # Handle empty input
    if not text or text.strip() == "":
        return {
            'sentiment': 'neutral',
            'confidence': 0.0,
            'probabilities': {'positive': 0.0, 'negative': 0.0}
        }
    
    # Clean text
    cleaned_text = clean_text(text)
    
    # Convert to vector
    text_vector = vectorizer.transform([cleaned_text])
    
    # Predict sentiment
    prediction = model.predict(text_vector)[0]
    
    # Get probabilities
    probabilities = model.predict_proba(text_vector)[0]
    
    # Get class labels (['negative','positive'])
    classes = model.classes_
    
    # Convert to dictionary
    prob_dict = {
        classes[i]: float(probabilities[i])
        for i in range(len(classes))
    }
    
    # Confidence of predicted class
    confidence = prob_dict[prediction]
    
    return {
        'sentiment': prediction,
        'confidence': float(confidence),
        'probabilities': prob_dict
    }