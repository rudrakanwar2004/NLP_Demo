# MODEL TRAINING MODULE
# This file trains sentiment analysis model

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from preprocessing import load_and_preprocess_data


def create_vectorizer():
    """
    Create Bag of Words vectorizer
    
    Bag of Words converts text into numbers by counting word frequency.
    Example: "good movie" → vector of word counts
    """
    
    vectorizer = CountVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    
    return vectorizer


def show_top_words(model, vectorizer, top_n=10):
    """
    Show most important positive and negative words
    Useful for debugging explainable AI
    """
    
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    
    top_positive = np.argsort(coefficients)[-top_n:]
    top_negative = np.argsort(coefficients)[:top_n]
    
    print("\nTop Positive Words:")
    for i in reversed(top_positive):
        print(f"  {feature_names[i]}")
    
    print("\nTop Negative Words:")
    for i in top_negative:
        print(f"  {feature_names[i]}")


def train_model(reviews, sentiments):
    """
    Train Logistic Regression sentiment model
    """
    
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    # Create vectorizer
    print("\nCreating Bag of Words vectorizer...")
    vectorizer = create_vectorizer()
    
    # Convert text to numbers
    print("Converting reviews to numbers...")
    X = vectorizer.fit_transform(reviews)
    y = sentiments
    
    print(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")
    print(f"Feature matrix shape: {X.shape}")
    
    # Split data
    print("\nSplitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    
    # Train Logistic Regression
    print("\n" + "-"*60)
    print("TRAINING LOGISTIC REGRESSION")
    print("-"*60)
    
    model = LogisticRegression(
        max_iter=2000,
        solver='lbfgs',
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label='positive')
    recall = recall_score(y_test, y_pred, pos_label='positive')
    f1 = f1_score(y_test, y_pred, pos_label='positive')
    
    labels = ['positive', 'negative']
    conf_matrix = confusion_matrix(y_test, y_pred, labels=labels)
    
    print(f"\nLogistic Regression Performance:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"            Pred_Pos   Pred_Neg")
    print(f"Actual_Pos     {conf_matrix[0][0]}         {conf_matrix[0][1]}")
    print(f"Actual_Neg     {conf_matrix[1][0]}         {conf_matrix[1][1]}")
    
    print("\n" + "="*60)
    print(f"✓ Model Accuracy: {accuracy:.4f}")
    print("="*60)
    
    # Show important words (Explainable AI)
    show_top_words(model, vectorizer)
    
    return {
        'model': model,
        'vectorizer': vectorizer,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'conf_matrix': conf_matrix
    }


def save_models(model, vectorizer):
    """
    Save trained model and vectorizer
    """
    
    os.makedirs('models', exist_ok=True)
    
    # Save model
    with open('models/sentiment_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("\n✓ Model saved: models/sentiment_model.pkl")
    
    # Save vectorizer
    with open('models/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("✓ Vectorizer saved: models/vectorizer.pkl")


def main():
    """Main training function"""
    
    # Load data
    reviews, sentiments = load_and_preprocess_data('datasets/IMDB Dataset.csv')
    
    # Train model
    results = train_model(reviews, sentiments)
    
    # Save model
    save_models(results['model'], results['vectorizer'])
    
    print("\n✓ Training complete!")


if __name__ == '__main__':
    main()