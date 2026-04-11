# EXPLAINABLE AI MODULE

import numpy as np
from src.preprocessing import clean_text


def get_word_contributions(cleaned_text, vectorizer, model):
    """
    Get contribution of each word in input
    
    contribution = coefficient * count
    """
    
    # Convert text to vector
    text_vector = vectorizer.transform([cleaned_text])
    
    # Get feature names
    feature_names = vectorizer.get_feature_names_out()
    
    # Get model coefficients
    coefficients = model.coef_[0]
    
    # Get counts
    counts = text_vector.toarray()[0]
    
    contributions = {}
    
    for i, count in enumerate(counts):
        if count > 0:
            word = feature_names[i]
            contributions[word] = coefficients[i] * count
    
    return contributions


def highlight_review(original_text, cleaned_text, vectorizer, model, sentiment):
    """
    Highlight words based on contribution
    """
    
    contributions = get_word_contributions(cleaned_text, vectorizer, model)
    
    # dynamic threshold
    values = np.array(list(contributions.values()))
    
    if len(values) == 0:
        return original_text
    
    threshold = np.std(values) * 0.5
    
    words = original_text.split()
    highlighted_html = ""
    
    for word in words:
        cleaned_word = clean_text(word)
        
        if cleaned_word in contributions:
            score = contributions[cleaned_word]
            
            # align with prediction
            if sentiment == "positive":
                if score > threshold:
                    highlighted_html += f'<span class="positive-word" title="supports positive">{word}</span> '
                elif score < -threshold:
                    highlighted_html += f'<span class="negative-word" title="opposes positive">{word}</span> '
                else:
                    highlighted_html += word + " "
            
            else:  # negative prediction
                if score < -threshold:
                    highlighted_html += f'<span class="negative-word" title="supports negative">{word}</span> '
                elif score > threshold:
                    highlighted_html += f'<span class="positive-word" title="opposes negative">{word}</span> '
                else:
                    highlighted_html += word + " "
        
        else:
            highlighted_html += word + " "
    
    return highlighted_html.strip()


def explain_prediction(original_text, cleaned_text, vectorizer, model, sentiment):
    """
    Generate explanation output
    """
    
    highlighted_text = highlight_review(
        original_text,
        cleaned_text,
        vectorizer,
        model,
        sentiment
    )
    
    return {
        "highlighted_text": highlighted_text
    }