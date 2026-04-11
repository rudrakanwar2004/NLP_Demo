# TEXT PREPROCESSING MODULE
# This file cleans and prepares review text for machine learning

import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download NLTK resources automatically
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Create global objects
lemmatizer = WordNetLemmatizer()

# IMPORTANT: keep negation words
stop_words = set(stopwords.words('english')) - {
    'not', 'no', 'nor', "n't", 'never'
}


def clean_text(text):
    """
    Clean and preprocess a single review
    
    Steps:
    1. Remove HTML tags
    2. Convert to lowercase
    3. Remove punctuation
    4. Remove numbers
    5. Tokenize
    6. Remove stopwords (except negations)
    7. Lemmatize words
    """
    
    if pd.isna(text) or text is None:
        return ""
    
    text = str(text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = re.sub(r'\d+', ' ', text)
    
    # Tokenize
    try:
        words = word_tokenize(text)
    except:
        words = text.split()
    
    # Remove stopwords but keep negations
    words = [w for w in words if w not in stop_words]
    
    # Lemmatize
    words = [lemmatizer.lemmatize(w) for w in words]
    
    # Remove very short words (optional but helpful)
    words = [w for w in words if len(w) > 2]
    
    # Join back
    cleaned_text = ' '.join(words)
    
    # Remove extra spaces
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    
    return cleaned_text


def load_and_preprocess_data(csv_file_path):
    """
    Load dataset and clean all reviews
    """
    
    print(f"Loading dataset from: {csv_file_path}")
    df = pd.read_csv(csv_file_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    print("\nCleaning reviews...")
    
    # Clean reviews
    df['review'] = df['review'].apply(clean_text)
    
    reviews = df['review'].values
    sentiments = df['sentiment'].values
    
    print("Preprocessing complete!")
    print(f"Total reviews: {len(reviews)}")
    
    return reviews, sentiments