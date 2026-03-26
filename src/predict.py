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
    
    Args:
        text: user input review
        model: trained Logistic Regression model
        vectorizer: fitted CountVectorizer
        
    Returns:
        dict: {
            'sentiment': 'positive' or 'negative',
            'confidence': float,
            'probabilities': {'positive': x, 'negative': y}
        }
    """
    
    # Handle empty input
    if not text or text.strip() == "":
        return {
            'sentiment': 'neutral',
            'confidence': 0.0,
            'probabilities': {'positive': 0.0, 'negative': 0.0}
        }
    
    # Clean the review text
    cleaned_text = clean_text(text)
    
    # Convert text into numbers using vectorizer
    text_vector = vectorizer.transform([cleaned_text])
    
    # Predict sentiment
    prediction = model.predict(text_vector)[0]
    
    # Get probability scores
    probabilities = model.predict_proba(text_vector)[0]
    
    # Map probabilities correctly to labels
    class_labels = model.classes_
    prob_dict = dict(zip(class_labels, probabilities))
    
    # Get confidence for predicted class
    confidence = prob_dict[prediction]
    
    return {
        'sentiment': prediction,
        'confidence': confidence,
        'probabilities': prob_dict
    }