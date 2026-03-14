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

# Create lemmatizer object
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """
    Clean and preprocess a single review text
    
    Steps:
    1. Remove HTML tags (like <br />)
    2. Convert to lowercase
    3. Remove punctuation
    4. Remove stopwords
    5. Tokenize (split into words)
    6. Lemmatize (convert words to base form)
    
    Args:
        text (str): Raw review text
        
    Returns:
        str: Cleaned and processed text
    """
    
    # Handle None or non-string values
    if pd.isna(text) or text is None:
        return ""
    
    text = str(text)
    
    # Step 1: Remove HTML tags (like <br />)
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Step 2: Convert to lowercase
    text = text.lower()
    
    # Step 3: Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Step 4: Tokenize (split into words)
    words = word_tokenize(text)
    
    # Remove stopwords (common words like 'the', 'is', 'a')
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]
    
    # Step 5: Lemmatize (convert to base form)
    # Example: 'running' becomes 'run', 'better' becomes 'good'
    words = [lemmatizer.lemmatize(word) for word in words]
    
    # Join words back into single string
    cleaned_text = ' '.join(words)
    
    return cleaned_text


def load_and_preprocess_data(csv_file_path):
    """
    Load dataset and preprocess all reviews
    
    Args:
        csv_file_path (str): Path to CSV file with 'review' and 'sentiment' columns
        
    Returns:
        tuple: (cleaned reviews, sentiment labels)
    """
    
    # Load CSV file
    print(f"Loading dataset from: {csv_file_path}")
    df = pd.read_csv(csv_file_path)
    
    # Check dataset shape
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Display first few rows
    print("\nFirst few rows:")
    print(df.head())
    
    # Apply cleaning to all reviews
    print("\nCleaning reviews...")
    df['review'] = df['review'].apply(clean_text)
    
    # Get reviews and sentiments
    reviews = df['review'].values
    sentiments = df['sentiment'].values
    
    print(f"Preprocessing complete!")
    print(f"Total reviews: {len(reviews)}")
    
    return reviews, sentiments
