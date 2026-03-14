# Movie Review Sentiment Analysis System

### Quick Start Guide

This project implements a **Machine Learning based Sentiment Analysis System** for movie reviews with **Explainable AI visualization**.

Users can enter a movie review and the system will:

* Predict **positive or negative sentiment**
* Highlight **important words influencing the prediction**
* Show **confidence score**
* Display **positive and negative words detected**

---

# Project Structure

```
NLP_SENTIMENT/
│
├── datasets/
│   ├── bollywood_movies.csv
│   └── IMDB Dataset.csv
│
├── models/
│   ├── sentiment_model.pkl
│   └── vectorizer.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   └── explain.py
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── script.js
│
├── app.py
└── requirements.txt
```

---

# Setup & Run Instructions

## 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

Dependencies include:

* Flask
* Pandas
* NumPy
* Scikit-Learn
* NLTK
* Matplotlib
* Seaborn

---

# 2️⃣ Train the Machine Learning Model

Run:

```bash
python src/train_model.py
```

This step will:

1. Load **IMDB dataset (50,000 reviews)**
2. Clean and preprocess text
3. Convert text into **Bag-of-Words vectors**
4. Train two models:

* Linear Support Vector Machine (LinearSVC)
* Multinomial Naive Bayes

5. Compare model performance
6. Save the best model into:

```
models/sentiment_model.pkl
models/vectorizer.pkl
```

### Training Time

Typically:

```
5 – 10 minutes
```

depending on system performance.

---

# 3️⃣ Start the Web Application

Run:

```bash
python app.py
```

This will:

* Load trained model
* Load vectorizer
* Load Bollywood movies dataset
* Start Flask server

Server runs at:

```
http://localhost:5000
```

---

# 4️⃣ Open the Application

Open browser and go to:

```
http://localhost:5000
```

Steps:

1. Search/select a movie
2. Enter a review
3. Click **Analyze Sentiment**
4. View prediction and explanation

---

# Machine Learning Architecture

## Feature Engineering

Uses **Bag-of-Words representation**

```
CountVectorizer
```

Parameters:

```
max_features = 5000
ngram_range = (1,2)
```

This means the model learns:

* single words
* two-word phrases

---

# Models Used

## Linear Support Vector Machine (Primary Model)

Advantages:

* Excellent for text classification
* Works well with sparse data
* High accuracy

---

## Multinomial Naive Bayes (Comparison Model)

Advantages:

* Very fast
* Works well for word count data
* Simple probabilistic model

---

# Evaluation Metrics

The training script prints:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

Typical accuracy:

```
85% – 90%
```

---

# Explainable AI Features

The system explains predictions by highlighting words.

Example review:

```
The acting was amazing but the story was boring
```

Result:

```
amazing  → Positive influence
boring   → Negative influence
```

Highlighted colors:

```
Green → Positive words
Red   → Negative words
```

The UI also displays:

* Positive word count
* Negative word count
* Influential word tags

---

# Web Interface Features

### Modern UI Design

Includes:

* Gradient background
* Responsive layout
* Card-based UI
* Smooth animations

---

### Interactive Elements

* Movie search dropdown
* Review textarea
* Loading spinner
* Animated result card
* Confidence bar animation
* Word highlight tooltips

---

# Example Usage

Input review:

```
This movie was absolutely fantastic! The acting was amazing but the story was boring at times.
```

Prediction:

```
Positive 😊
Confidence: 0.85
```

Highlighted words:

```
fantastic → positive
amazing   → positive
boring    → negative
```

---

# Troubleshooting

### Model Not Found

Run:

```
python src/train_model.py
```

---

### NLTK Resource Error

NLTK resources download automatically during training.

If needed manually run:

```
python -m nltk.downloader stopwords wordnet
```

---

### Port Already in Use

Change port in `app.py`:

```python
app.run(port=5001)
```

---

### Predictions Slow First Time

The model loads into memory on first request.
Subsequent predictions are very fast.

---

# Dataset Information

## IMDB Dataset (Training)

* 50,000 labeled movie reviews
* Balanced dataset

```
25,000 positive
25,000 negative
```

Used for training ML models.

---

## Bollywood Movies Dataset

Contains movie metadata:

* title
* year
* rating

Used only for UI movie selection.

---

# Customization Ideas

You can extend the project by:

### ML Improvements

* Use TF-IDF instead of Bag-of-Words
* Try Logistic Regression
* Try Random Forest
* Add LIME explanations

---

### UI Improvements

* Dark mode
* Word explanation tooltips
* Live typing sentiment detection
* Chart visualizations

---

# Performance Summary

| Metric          | Value    |
| --------------- | -------- |
| Training time   | 5-10 min |
| Prediction time | <100 ms  |
| Model size      | ~8 MB    |
| Accuracy        | ~88%     |

---

# Run Commands Summary

```
python src/train_model.py
python app.py
```

---