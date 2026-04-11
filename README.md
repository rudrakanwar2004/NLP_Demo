# 🎬 Movie Review Sentiment Analysis System

## 🌐 Live Demo

You can try the project here:

```bash
https://movie-sentiment-analyzer-ie2r.onrender.com/
```

---

## 📌 About the Project

This project is a **Machine Learning based Sentiment Analysis System**.

It takes a movie review as input and:

* predicts whether the review is **positive or negative**
* shows **confidence of prediction**
* highlights **important words responsible for the result**
* explains **which words influence the prediction**

---

## 📂 Project Structure

```
NLP_SENTIMENT/

datasets/
    IMDB Dataset.csv

models/
    sentiment_model.pkl
    vectorizer.pkl

src/
    preprocessing.py
    train_model.py
    predict.py
    explain.py

templates/
    index.html

static/
    style.css
    script.js

app.py
requirements.txt
```

---

## ⚙️ How to Run the Project

### 1️⃣ Install Requirements

```bash
pip install -r requirements.txt
```

---

### 2️⃣ Train the Model

```bash
python src/train_model.py
```

This will:

* load IMDB dataset (50k reviews)
* clean the text
* convert text into numbers using Bag of Words
* train Logistic Regression model
* save model files in `models/`

---

### 3️⃣ Run the App

```bash
python app.py
```

Open in browser:

```
http://localhost:5000
```

---

## 🧠 How It Works

### Text Processing

* convert to lowercase
* remove HTML tags
* remove punctuation
* remove stopwords
* tokenize words
* lemmatize words

---

### Feature Engineering

Uses **Bag of Words**

```bash
CountVectorizer(max_features=5000, ngram_range=(1,2))
```

---

### Model Used

**Logistic Regression**

Reason:

* good for text classification
* gives probability (confidence score)
* helps in explainable AI

---

## 📊 Output

The system shows:

* **Sentiment** → Positive 😊 / Negative 😞
* **Confidence Score** → e.g. 87%
* **Highlighted Review**

---

## 🔍 Explainable AI

Words are highlighted based on their contribution:

```bash
contribution = coefficient × word frequency
```

Meaning:

* 🟢 Green → supports prediction
* 🔴 Red → opposes prediction

---

### Example

Input:

```bash
The acting was amazing but the story was boring
```

Output:

* amazing → positive
* boring → negative

---

## 🎨 UI Features

* modern animated UI
* gradient background
* loading spinner
* confidence indicator
* word highlighting
* smooth animations
* responsive layout

---

## 🌐 Deployment

Project is deployed using **Render**:

```
http://movie-sentiment-analyzer-ie2r.onrender.com/
```

---

## 🛠 Common Errors

### Model not found

```bash
python src/train_model.py
```

---

### NLTK error

```bash
python -m nltk.downloader punkt stopwords wordnet omw-1.4
```

---

### Port already in use

Change in `app.py`:

```python
app.run(port=5001)
```

---

## 📊 Dataset

**IMDB Dataset**

* 50,000 reviews
* 25k positive
* 25k negative

---

## 🚀 Future Improvements

* use TF-IDF
* try deep learning (LSTM / BERT)
* add charts for explanation
* real-time prediction while typing

---

## ▶️ Run Commands

```bash
python src/train_model.py
python app.py
```

---

## ❤️ Conclusion

This project shows how Machine Learning can be used to:

* understand user opinions
* classify text data
* provide explainable results
* visualize important words influencing prediction