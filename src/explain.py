# EXPLAINABLE AI MODULE (FIXED LOGIC)

import numpy as np
from src.preprocessing import clean_text


def get_word_contributions(cleaned_text, vectorizer, model):
    """
    Get contribution of each word in input
    """
    
    text_vector = vectorizer.transform([cleaned_text])
    
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    word_counts = text_vector.toarray()[0]
    
    contributions = {}
    
    for idx, count in enumerate(word_counts):
        if count > 0:
            word = feature_names[idx]
            contributions[word] = coefficients[idx] * count
    
    return contributions


def highlight_review(original_text, cleaned_text, vectorizer, model, sentiment):
    """
    Highlight words based on whether they SUPPORT or OPPOSE prediction
    """
    
    contributions = get_word_contributions(cleaned_text, vectorizer, model)
    
    original_words = original_text.split()
    highlighted_html = ""
    
    for word in original_words:
        cleaned_word = clean_text(word).strip()
        
        if not cleaned_word or cleaned_word not in contributions:
            highlighted_html += word + " "
            continue
        
        score = contributions[cleaned_word]
        
        # 🔥 KEY FIX: align with prediction
        if sentiment == 'positive':
            if score > 0.05:
                # supports positive → green
                highlighted_html += f'<span class="positive-word" title="supports positive">{word}</span> '
            elif score < -0.05:
                # opposes positive → red
                highlighted_html += f'<span class="negative-word" title="opposes positive">{word}</span> '
            else:
                highlighted_html += word + " "
        
        elif sentiment == 'negative':
            if score < -0.05:
                # supports negative → red
                highlighted_html += f'<span class="negative-word" title="supports negative">{word}</span> '
            elif score > 0.05:
                # opposes negative → green
                highlighted_html += f'<span class="positive-word" title="opposes negative">{word}</span> '
            else:
                highlighted_html += word + " "
    
    return highlighted_html.strip()


def explain_prediction(original_text, cleaned_text, vectorizer, model, sentiment):
    
    highlighted_text = highlight_review(
        original_text,
        cleaned_text,
        vectorizer,
        model,
        sentiment
    )
    
    return {
        'highlighted_text': highlighted_text
    }