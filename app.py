# FLASK WEB APPLICATION
# This file creates the web interface

from flask import Flask, render_template, request, jsonify
from src.predict import load_model_and_vectorizer, predict_sentiment
from src.explain import explain_prediction
from src.preprocessing import clean_text

# Create Flask app
app = Flask(__name__, template_folder='templates', static_folder='static')

# Load model ONCE at startup (Flask 3 compatible)
print("Loading model and vectorizer...")
model, vectorizer = load_model_and_vectorizer()

if model is None or vectorizer is None:
    raise RuntimeError("Model not found. Run: python src/train_model.py")

print("✓ Model loaded successfully!")


@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    API endpoint for sentiment prediction
    """
    
    try:
        data = request.get_json()
        
        # Validate request
        if not data or 'review' not in data:
            return jsonify({
                'success': False,
                'error': 'Invalid request'
            }), 400
        
        review_text = data.get('review', '').strip()
        
        # Validate input text
        if not review_text:
            return jsonify({
                'success': False,
                'error': 'Please enter a review'
            }), 400
        
        if len(review_text) < 10:
            return jsonify({
                'success': False,
                'error': 'Review must be at least 10 characters'
            }), 400
        
        # Clean text
        cleaned_text = clean_text(review_text)
        
        # Predict sentiment (returns dict)
        prediction_result = predict_sentiment(review_text, model, vectorizer)
        
        sentiment = prediction_result['sentiment']
        confidence = prediction_result['confidence']
        
        # Explain prediction (IMPORTANT: pass sentiment)
        explanation = explain_prediction(
            review_text,
            cleaned_text,
            vectorizer,
            model,
            sentiment
        )
        
        # Final response
        return jsonify({
            'success': True,
            'sentiment': sentiment,
            'confidence': round(float(confidence), 4),
            'highlighted_text': explanation['highlighted_text']
        })
    
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({
            'success': False,
            'error': 'Something went wrong during prediction'
        }), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("SENTIMENT ANALYSIS WEB APP")
    print("="*60)
    print("\nServer running at: http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    
    app.run(debug=True, port=5000)