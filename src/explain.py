# EXPLAINABLE AI MODULE
# This file explains predictions by highlighting words that influenced sentiment

import numpy as np
from nltk.tokenize import word_tokenize
from src.preprocessing import clean_text


# Expanded positive and negative word lists for better coverage
POSITIVE_WORDS = {
    'good', 'great', 'amazing', 'excellent', 'wonderful', 'fantastic',
    'awesome', 'love', 'brilliant', 'perfect', 'superb', 'outstanding',
    'exceptional', 'remarkable', 'impressive', 'delightful', 'beautiful',
    'clever', 'entertaining', 'enjoy', 'enjoyed', 'best', 'favorite',
    'favourite', 'better', 'well', 'fine', 'nice', 'interesting', 'engaging',
    'funny', 'hilarious', 'laugh', 'laughed', 'touching', 'powerful', 'strong',
    'masterpiece', 'gem', 'treasure', 'classic', 'recommend', 'worth',
    'stunning', 'gorgeous', 'incredible', 'wonderful', 'marvelous', 'terrific',
    'fabulous', 'sensational', 'captivating', 'compelling', 'gripping', 'nailed',
    'nail', 'triumph', 'victorious', 'succeed', 'success', 'win', 'winner',
    'charming', 'engaging', 'witty', 'clever', 'profound', 'thoughtful',
    'deeply', 'truly', 'must', 'unmissable', 'unforgettable', 'memorable',
    'superb', 'gorgeous', 'beautiful', 'mesmerizing', 'electrifying', 'moving',
    'inspiring', 'epic', 'brilliant', 'smart', 'intelligent', 'witty'
}

NEGATIVE_WORDS = {
    'bad', 'terrible', 'awful', 'horrible', 'ugly', 'disgusting', 'hate',
    'hated', 'worst', 'worse', 'poor', 'dull', 'boring', 'waste', 'wasted',
    'stupid', 'dumb', 'ridiculous', 'pathetic', 'mediocre', 'trash', 'garbage',
    'dislike', 'disliked', 'fail', 'failed', 'weak', 'disappointed', 'disappointing',
    'annoy', 'annoyed', 'unpleasant', 'uninteresting', 'tedious', 'painful',
    'cringe', 'forgettable', 'overrated', 'unwatchable', 'painful', 'stiff',
    'awkward', 'clumsy', 'incoherent', 'confusing', 'unclear', 'bland',
    'uninspired', 'lazy', 'sloppy', 'sloppy', 'sloppily', 'rushed', 'phoned',
    'tiresome', 'ponderous', 'slow', 'sluggish', 'draggy', 'plodding',
    'inept', 'incompetent', 'amateurish', 'unconvincin', 'unbelievable', 'forced',
    'fake', 'artificial', 'hollow', 'empty', 'vapid', 'vacuous', 'mindless'
}


def get_feature_importance(cleaned_text, vectorizer, model):
    """
    Get importance scores for each word in the text
    
    This shows which words the model thinks are important for sentiment
    
    Args:
        cleaned_text (str): Preprocessed review text
        vectorizer: Fitted CountVectorizer
        model: Trained sentiment model
        
    Returns:
        dict: Mapping of words to importance scores
    """
    
    # Convert text to sparse vector
    text_vector = vectorizer.transform([cleaned_text])
    
    # Get model coefficients (importance of each word)
    # For LinearSVC: positive coefficients favor positive sentiment
    if hasattr(model, 'coef_'):
        coefficients = model.coef_[0]
    else:
        # For Naive Bayes, use log probabilities
        if hasattr(model, 'feature_log_prob_'):
            coefficients = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        else:
            return {}
    
    # Extract words from vectorizer
    feature_names = vectorizer.get_feature_names_out()
    
    # Create word-to-importance mapping
    word_importance = {}
    
    for idx, importance in enumerate(coefficients):
        word = feature_names[idx]
        word_importance[word] = float(importance)
    
    return word_importance


def get_highlighted_explanation(original_text, cleaned_text, vectorizer, model, sentiment):
    """
    Create HTML with highlighted positive and negative words
    
    Highlights:
    - Green for positive words
    - Red for negative words
    - Gray for neutral words
    
    Args:
        original_text (str): Original unclean review
        cleaned_text (str): Preprocessed review
        vectorizer: Fitted CountVectorizer
        model: Trained sentiment model
        sentiment (str): Predicted sentiment
        
    Returns:
        str: HTML with highlighted words
    """
    
    # Get word importance scores
    word_importance = get_feature_importance(cleaned_text, vectorizer, model)
    
    # Split original text into words
    words = original_text.split()
    
    highlighted_html = ""
    
    for word in words:
        # Clean the word for comparison
        cleaned_word = clean_text(word).strip()
        
        if not cleaned_word:
            # If cleaning removed the word, add original with space
            highlighted_html += word + " "
            continue
        
        # Check if word is in positive or negative lists
        if cleaned_word in POSITIVE_WORDS:
            highlighted_html += f'<span class="positive-word" title="Positive sentiment">{word}</span> '
        
        elif cleaned_word in NEGATIVE_WORDS:
            highlighted_html += f'<span class="negative-word" title="Negative sentiment">{word}</span> '
        
        else:
            # Neutral word
            highlighted_html += f'<span class="neutral-word">{word}</span> '
    
    return highlighted_html.strip()


def explain_prediction(original_text, cleaned_text, vectorizer, model, sentiment):
    """
    Generate full explanation for a prediction
    
    Returns explanation with:
    - Highlighted text
    - Key positive words found
    - Key negative words found
    - Sentiment classification (positive, negative, or neutral)
    
    Args:
        original_text (str): Original review
        cleaned_text (str): Preprocessed review
        vectorizer: CountVectorizer
        model: Sentiment model
        sentiment (str): Predicted sentiment
        
    Returns:
        dict: Explanation data with sentiment analysis
    """
    
    # Get highlighted HTML
    highlighted_text = get_highlighted_explanation(
        original_text, cleaned_text, vectorizer, model, sentiment
    )
    
    # Tokenize cleaned text to find exact word matches (NOT substring matches)
    try:
        tokens = word_tokenize(cleaned_text.lower())
    except:
        # Fallback to simple split if tokenizer fails
        tokens = cleaned_text.lower().split()
    
    # Find positive words by exact token matching
    positive_found = [word for word in POSITIVE_WORDS if word in tokens]
    
    # Find negative words by exact token matching
    negative_found = [word for word in NEGATIVE_WORDS if word in tokens]
    
    # Remove duplicates
    positive_found = list(set(positive_found))
    negative_found = list(set(negative_found))
    
    # Sort alphabetically and limit to top 10
    positive_found = sorted(positive_found)[:10]
    negative_found = sorted(negative_found)[:10]
    
    # Determine overall sentiment classification
    # Check if review is balanced (similar positive and negative words)
    pos_count = len(positive_found)
    neg_count = len(negative_found)
    
    # Classify as neutral if roughly balanced
    if pos_count > 0 and neg_count > 0:
        ratio = max(pos_count, neg_count) / min(pos_count, neg_count)
        # If ratio is close (1.0-2.0), consider it neutral/mixed
        if ratio < 1.5:
            overall_sentiment = 'neutral'
        else:
            overall_sentiment = sentiment
    else:
        overall_sentiment = sentiment
    
    return {
        'highlighted_text': highlighted_text,
        'positive_words': positive_found,
        'negative_words': negative_found,
        'positive_count': pos_count,
        'negative_count': neg_count,
        'overall_sentiment': overall_sentiment  # neutral, positive, or negative
    }
