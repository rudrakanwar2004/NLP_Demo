# MODEL TRAINING MODULE
# This file trains ML models for sentiment analysis

import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import preprocessing module
from preprocessing import load_and_preprocess_data


def create_bag_of_words_vectorizer():
    """
    Create Bag of Words vectorizer
    
    Bag of Words approach:
    - Counts how many times each word appears in a review
    - Ignores word order and grammar
    - Creates a numeric vector for each review
    - Example: "good" appears 3 times, "bad" appears 1 time
    
    Parameters:
    - max_features: Use only top 5000 most common words
    - ngram_range: (1,2) means single words AND two-word combinations
                   Example: "very good" treated as one feature
    
    Returns:
        CountVectorizer: Vector converter object
    """
    
    vectorizer = CountVectorizer(
        max_features=5000,      # Use top 5000 words
        ngram_range=(1, 2),     # Single words + 2-word combinations
        min_df=2,               # Word must appear at least 2 times
        max_df=0.95             # Word can appear in max 95% of documents
    )
    
    return vectorizer


def train_models(reviews, sentiments):
    """
    Train two sentiment classification models
    
    Models trained:
    1. Linear Support Vector Machine (LinearSVC) - Finds best line separating sentiments
    2. Multinomial Naive Bayes - Probability-based classifier
    
    Args:
        reviews (array): Cleaned review texts
        sentiments (array): Sentiment labels (positive/negative)
        
    Returns:
        dict: Contains trained models, vectorizer, and performance metrics
    """
    
    print("\n" + "="*60)
    print("STARTING MODEL TRAINING")
    print("="*60)
    
    # Step 1: Create vectorizer
    print("\nStep 1: Creating Bag of Words vectorizer...")
    vectorizer = create_bag_of_words_vectorizer()
    
    # Step 2: Convert text to numeric vectors
    print("Step 2: Converting reviews to numeric vectors...")
    X = vectorizer.fit_transform(reviews)
    y = sentiments
    
    print(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"  - Rows (reviews): {X.shape[0]}")
    print(f"  - Columns (words): {X.shape[1]}")
    
    # Step 3: Split into training and testing sets
    print("\nStep 3: Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,          # Use 20% for testing
        random_state=42,
        stratify=y              # Keep same sentiment ratio in both sets
    )
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    
    # Dictionary to store results
    results = {}
    
    # ===== MODEL 1: Linear SVC =====
    print("\n" + "-"*60)
    print("TRAINING MODEL 1: Linear Support Vector Machine (LinearSVC)")
    print("-"*60)
    
    model_svc = LinearSVC(
        max_iter=2000,          # Maximum iterations
        random_state=42,
        C=1.0                   # Regularization strength
    )
    model_svc.fit(X_train, y_train)
    
    # Predict and evaluate
    y_pred_svc = model_svc.predict(X_test)
    
    accuracy_svc = accuracy_score(y_test, y_pred_svc)
    precision_svc = precision_score(y_test, y_pred_svc, labels=['positive', 'negative'], average='weighted')
    recall_svc = recall_score(y_test, y_pred_svc, labels=['positive', 'negative'], average='weighted')
    f1_svc = f1_score(y_test, y_pred_svc, labels=['positive', 'negative'], average='weighted')
    conf_matrix_svc = confusion_matrix(y_test, y_pred_svc, labels=['positive', 'negative'])
    
    print(f"\nLinearSVC Performance:")
    print(f"  Accuracy:  {accuracy_svc:.4f}")
    print(f"  Precision: {precision_svc:.4f}")
    print(f"  Recall:    {recall_svc:.4f}")
    print(f"  F1 Score:  {f1_svc:.4f}")
    print(f"\nConfusion Matrix (LinearSVC):")
    print(f"  True Positive (predicted positive): {conf_matrix_svc[0][0]}")
    print(f"  False Negative: {conf_matrix_svc[0][1]}")
    print(f"  False Positive: {conf_matrix_svc[1][0]}")
    print(f"  True Negative: {conf_matrix_svc[1][1]}")
    
    results['svc'] = {
        'model': model_svc,
        'accuracy': accuracy_svc,
        'precision': precision_svc,
        'recall': recall_svc,
        'f1': f1_svc,
        'conf_matrix': conf_matrix_svc
    }
    
    # ===== MODEL 2: Multinomial Naive Bayes =====
    print("\n" + "-"*60)
    print("TRAINING MODEL 2: Multinomial Naive Bayes")
    print("-"*60)
    
    model_nb = MultinomialNB()
    model_nb.fit(X_train, y_train)
    
    # Predict and evaluate
    y_pred_nb = model_nb.predict(X_test)
    
    accuracy_nb = accuracy_score(y_test, y_pred_nb)
    precision_nb = precision_score(y_test, y_pred_nb, labels=['positive', 'negative'], average='weighted')
    recall_nb = recall_score(y_test, y_pred_nb, labels=['positive', 'negative'], average='weighted')
    f1_nb = f1_score(y_test, y_pred_nb, labels=['positive', 'negative'], average='weighted')
    conf_matrix_nb = confusion_matrix(y_test, y_pred_nb, labels=['positive', 'negative'])
    
    print(f"\nMultinomial Naive Bayes Performance:")
    print(f"  Accuracy:  {accuracy_nb:.4f}")
    print(f"  Precision: {precision_nb:.4f}")
    print(f"  Recall:    {recall_nb:.4f}")
    print(f"  F1 Score:  {f1_nb:.4f}")
    print(f"\nConfusion Matrix (Naive Bayes):")
    print(f"  True Positive (predicted positive): {conf_matrix_nb[0][0]}")
    print(f"  False Negative: {conf_matrix_nb[0][1]}")
    print(f"  False Positive: {conf_matrix_nb[1][0]}")
    print(f"  True Negative: {conf_matrix_nb[1][1]}")
    
    results['nb'] = {
        'model': model_nb,
        'accuracy': accuracy_nb,
        'precision': precision_nb,
        'recall': recall_nb,
        'f1': f1_nb,
        'conf_matrix': conf_matrix_nb
    }
    
    # ===== MODEL COMPARISON =====
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    print(f"\nLinearSVC    Accuracy: {accuracy_svc:.4f} | F1: {f1_svc:.4f}")
    print(f"Naive Bayes  Accuracy: {accuracy_nb:.4f} | F1: {f1_nb:.4f}")
    
    # Select best model
    if accuracy_svc >= accuracy_nb:
        print(f"\n✓ BEST MODEL: LinearSVC (Accuracy: {accuracy_svc:.4f})")
        best_model = model_svc
        best_name = 'LinearSVC'
    else:
        print(f"\n✓ BEST MODEL: Multinomial Naive Bayes (Accuracy: {accuracy_nb:.4f})")
        best_model = model_nb
        best_name = 'Naive Bayes'
    
    print("="*60)
    
    return {
        'best_model': best_model,
        'best_model_name': best_name,
        'vectorizer': vectorizer,
        'results': results,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred_svc': y_pred_svc,
        'y_pred_nb': y_pred_nb
    }


def save_models(best_model, vectorizer):
    """
    Save trained model and vectorizer to disk
    
    Args:
        best_model: Trained ML model
        vectorizer: Fitted CountVectorizer
    """
    
    # Create models folder if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save model
    model_path = 'models/sentiment_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"\n✓ Model saved: {model_path}")
    
    # Save vectorizer
    vectorizer_path = 'models/vectorizer.pkl'
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"✓ Vectorizer saved: {vectorizer_path}")


def main():
    """Main function to run model training"""
    
    # Load and preprocess IMDB dataset
    reviews, sentiments = load_and_preprocess_data('datasets/IMDB Dataset.csv')
    
    # Train models
    training_results = train_models(reviews, sentiments)
    
    # Save best model
    save_models(
        training_results['best_model'],
        training_results['vectorizer']
    )
    
    print("\n✓ Training complete!")


if __name__ == '__main__':
    main()
