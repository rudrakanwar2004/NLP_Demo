# FLASK WEB APPLICATION
# This file creates the web interface for the sentiment analysis system

from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
from src.predict import load_model_and_vectorizer, predict_sentiment
from src.explain import explain_prediction
from src.preprocessing import clean_text

# Create Flask app
app = Flask(__name__, template_folder='templates', static_folder='static')

# Global variables to store model and data
model = None
vectorizer = None
bollywood_movies = None


@app.before_request
def load_resources():
    """
    Load model, vectorizer, and movie data before first request
    This runs only once when the app starts
    """
    
    global model, vectorizer, bollywood_movies
    
    # Load model and vectorizer if not already loaded
    if model is None:
        model, vectorizer = load_model_and_vectorizer()
        
        if model is None or vectorizer is None:
            print("ERROR: Could not load model or vectorizer!")
            return "Error: Model not found. Please run training first.", 500
    
    # Load Bollywood movies for dropdown selection
    if bollywood_movies is None:
        try:
            bollywood_movies = pd.read_csv('datasets/bollywood_movies.csv')
            print(f"✓ Loaded {len(bollywood_movies)} movies from Bollywood dataset")
        except Exception as e:
            print(f"Warning: Could not load Bollywood movies: {e}")
            bollywood_movies = pd.DataFrame()


@app.route('/')
def index():
    """
    Render the main page
    """
    
    # Get list of movies for dropdown
    movies_list = []
    if not bollywood_movies.empty:
        movies_list = bollywood_movies.to_dict('records')
    
    return render_template('index.html', movies=movies_list)


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    API endpoint for sentiment prediction
    
    Receives:
    {
        "review": "text of review",
        "movie_id": "optional movie id"
    }
    
    Returns:
    {
        "sentiment": "positive" or "negative",
        "overall_sentiment": "positive", "negative", or "neutral",
        "highlighted_text": "HTML with highlights",
        "positive_words": [...],
        "negative_words": [...],
        "confidence": 0.95,
        "success": true
    }
    """
    
    try:
        # Get review text from request
        data = request.get_json()
        review_text = data.get('review', '').strip()
        
        # Validate input
        if not review_text:
            return jsonify({
                'success': False,
                'error': 'Please enter a review'
            }), 400
        
        if len(review_text) < 10:
            return jsonify({
                'success': False,
                'error': 'Review must be at least 10 characters long'
            }), 400
        
        # Clean the text
        cleaned_text = clean_text(review_text)
        
        # Make prediction
        sentiment, confidence = predict_sentiment(review_text, model, vectorizer)
        
        # Get explanation
        explanation = explain_prediction(
            review_text,
            cleaned_text,
            vectorizer,
            model,
            sentiment
        )
        
        # Prepare response
        response = {
            'success': True,
            'sentiment': sentiment,
            'overall_sentiment': explanation.get('overall_sentiment', sentiment),  # Add overall sentiment classification
            'highlighted_text': explanation['highlighted_text'],
            'positive_words': explanation['positive_words'],
            'negative_words': explanation['negative_words'],
            'positive_count': explanation['positive_count'],
            'negative_count': explanation['negative_count'],
            'confidence': float(confidence)
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error in prediction: {e}")
        return jsonify({
            'success': False,
            'error': f'Prediction error: {str(e)}'
        }), 500


@app.route('/api/movie/<int:movie_id>')
def get_movie_details(movie_id):
    """
    Get details for a specific movie
    
    Returns:
    {
        "title": "movie name",
        "year": 2023,
        "rating": 7.5
    }
    """
    
    try:
        if bollywood_movies.empty:
            return jsonify({'error': 'Movie data not available'}), 404
        
        # Find movie by ID (assuming ID is index)
        if movie_id < len(bollywood_movies):
            movie = bollywood_movies.iloc[movie_id]
            
            return jsonify({
                'title': str(movie.get('title', 'Unknown')),
                'year': int(movie.get('year', 0)) if pd.notna(movie.get('year')) else 0,
                'rating': float(movie.get('rating', 0)) if pd.notna(movie.get('rating')) else 0
            })
        else:
            return jsonify({'error': 'Movie not found'}), 404
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/models-info')
def models_info():
    """
    Get information about loaded models
    
    Returns model type and training info
    """
    
    try:
        model_name = type(model).__name__
        
        return jsonify({
            'model_type': model_name,
            'vectorizer': 'CountVectorizer',
            'max_features': 5000,
            'ngram_range': '(1,2)'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS WEB APPLICATION")
    print("="*60)
    print("\nStarting Flask server...")
    print("Open your browser and go to: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    # Run Flask app
    app.run(debug=True, port=5000)
