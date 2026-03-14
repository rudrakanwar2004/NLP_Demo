# PREDICTION MODULE
# This file loads the trained model and makes sentiment predictions

import pickle
import numpy as np
from src.preprocessing import clean_text


def sigmoid(x):
    """
    Convert raw score to probability (0-1) using sigmoid function
    
    This normalizes the raw decision function output to a confidence score
    
    Args:
        x (float): Raw decision function value
        
    Returns:
        float: Normalized confidence between 0 and 1
    """
    try:
        return 1 / (1 + np.exp(-x))
    except:
        return 0.5


def load_model_and_vectorizer():
    """
    Load pre-trained model and vectorizer from disk
    
    Returns:
        tuple: (model, vectorizer) or (None, None) if files not found
    """
    
    try:
        # Load model
        with open('models/sentiment_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load vectorizer
        with open('models/vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        
        return model, vectorizer
    
    except FileNotFoundError:
        print("Error: Model or vectorizer files not found!")
        print("Please run: python src/train_model.py")
        return None, None


def predict_sentiment(text, model, vectorizer):
    """
    Predict sentiment of a given review text with normalized confidence
    
    Steps:
    1. Clean the input text
    2. Convert text to numeric vector using vectorizer
    3. Use model to predict sentiment
    4. Calculate normalized confidence score (0-1)
    
    Args:
        text (str): Review text to analyze
        model: Trained sentiment model
        vectorizer: Fitted CountVectorizer
        
    Returns:
        tuple: (prediction, confidence)
                prediction: 'positive' or 'negative'
                confidence: float between 0 and 1 (0.5 = uncertain, 1.0 = very confident)
    """
    
    # Step 1: Clean the text
    cleaned_text = clean_text(text)
    
    # Step 2: Convert to vector (transform)
    text_vector = vectorizer.transform([cleaned_text])
    
    # Step 3: Make prediction
    prediction = model.predict(text_vector)[0]
    
    # Step 4: Get confidence score
    # Use decision_function (distance from decision boundary)
    decision_scores = model.decision_function(text_vector)
    raw_score = decision_scores[0]
    
    # Normalize score to 0-1 using sigmoid function
    # This converts distance to probability
    # Score > 0 = positive, Score < 0 = negative
    confidence = sigmoid(raw_score)
    
    # Adjust confidence to be more meaningful
    # If prediction is negative, flip confidence (so always represents certainty)
    if prediction == 'negative':
        confidence = 1 - confidence
    
    # Ensure confidence is at least 0.5 (we predicted something)
    confidence = max(confidence, 0.5)
    
    return prediction, confidence


def predict_sentiment_proba(text, model, vectorizer):
    """
    Get probability distribution for sentiment prediction
    
    Note: LinearSVC doesn't have predict_proba, so use decision_function
    Naive Bayes has predict_proba
    
    Args:
        text (str): Review text
        model: Trained model
        vectorizer: Fitted CountVectorizer
        
    Returns:
        dict: Probabilities for each sentiment
    """
    
    cleaned_text = clean_text(text)
    text_vector = vectorizer.transform([cleaned_text])
    
    prediction = model.predict(text_vector)[0]
    
    # Try to get probabilities (works with Naive Bayes)
    try:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(text_vector)[0]
            return {
                'positive': float(proba[list(model.classes_).index('positive')]) if 'positive' in model.classes_ else 0,
                'negative': float(proba[list(model.classes_).index('negative')]) if 'negative' in model.classes_ else 0,
                'prediction': prediction
            }
    except:
        pass
    
    # Fallback for LinearSVC
    return {
        'positive': 1.0 if prediction == 'positive' else 0.0,
        'negative': 1.0 if prediction == 'negative' else 0.0,
        'prediction': prediction
    }
