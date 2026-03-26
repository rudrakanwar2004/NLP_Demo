// SENTIMENT ANALYSIS JAVASCRIPT

const reviewText = document.getElementById('reviewText');
const predictButton = document.getElementById('predictButton');
const clearButton = document.getElementById('clearButton');
const loadingSpinner = document.getElementById('loadingSpinner');
const resultsContainer = document.getElementById('resultsContainer');
const errorMessage = document.getElementById('errorMessage');
const sentimentCard = document.getElementById('sentimentCard');
const sentimentIcon = document.getElementById('sentimentIcon');
const sentimentBadge = document.getElementById('sentimentBadge');
const confidenceRing = document.getElementById('confidenceRing');
const confidenceValue = document.getElementById('confidenceValue');
const summaryText = document.getElementById('summaryText');
const highlightedReview = document.getElementById('highlightedReview');
const sampleButtons = document.querySelectorAll('.sample-btn');

const samples = [
    "This movie was absolutely fantastic with brilliant acting and an engaging story.",
    "This movie was terrible, boring, and a complete waste of time.",
    "The acting was amazing but the story was boring."
];

function setButtonState(isLoading) {
    predictButton.disabled = isLoading;
    clearButton.disabled = isLoading;

    if (isLoading) {
        predictButton.classList.add('btn-loading');
        predictButton.innerHTML = '<span class="btn-icon">⏳</span> Analyzing…';
    } else {
        predictButton.classList.remove('btn-loading');
        predictButton.innerHTML = '<span class="btn-icon">✨</span> Analyze Sentiment';
    }
}

function showLoading() {
    loadingSpinner.style.display = 'flex';
    loadingSpinner.classList.add('visible');
}

function hideLoading() {
    loadingSpinner.classList.remove('visible');
    loadingSpinner.style.display = 'none';
}

function showResults() {
    resultsContainer.style.display = 'grid';
    requestAnimationFrame(() => {
        resultsContainer.classList.add('visible');
    });

    setTimeout(() => {
        resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 120);
}

function hideResults() {
    resultsContainer.classList.remove('visible');
    resultsContainer.style.display = 'none';
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
    errorMessage.classList.add('visible');

    setTimeout(() => {
        errorMessage.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 50);
}

function hideError() {
    errorMessage.classList.remove('visible');
    errorMessage.style.display = 'none';
}

function resetResultView() {
    sentimentCard.classList.remove('positive', 'negative');
    sentimentIcon.textContent = '⏳';
    sentimentBadge.textContent = 'Waiting';
    confidenceValue.textContent = '0%';
    confidenceRing.style.setProperty('--confidence', '0');
    summaryText.textContent = 'Your result will appear here after prediction.';
    highlightedReview.innerHTML = '';
}

function animateConfidence(targetPercent) {
    let current = 0;
    const duration = 900;
    const start = performance.now();

    function step(now) {
        const progress = Math.min((now - start) / duration, 1);
        current = Math.round(targetPercent * progress);

        confidenceValue.textContent = `${current}%`;
        confidenceRing.style.setProperty('--confidence', current);

        if (progress < 1) {
            requestAnimationFrame(step);
        }
    }

    requestAnimationFrame(step);
}

function displayResults(result) {
    const sentiment = result.sentiment;
    const confidence = Math.max(0, Math.min(1, result.confidence));
    const confidencePercent = Math.round(confidence * 100);

    resetResultView();

    if (sentiment === 'positive') {
        sentimentCard.classList.add('positive');
        sentimentIcon.textContent = '😊';
        sentimentBadge.textContent = 'POSITIVE';
        summaryText.textContent = 'The model found a positive overall tone in your review.';
    } else if (sentiment === 'negative') {
        sentimentCard.classList.add('negative');
        sentimentIcon.textContent = '😞';
        sentimentBadge.textContent = 'NEGATIVE';
        summaryText.textContent = 'The model found a negative overall tone in your review.';
    } else {
        sentimentIcon.textContent = '⚪';
        sentimentBadge.textContent = 'UNKNOWN';
        summaryText.textContent = 'No strong sentiment was detected.';
    }

    animateConfidence(confidencePercent);
    highlightedReview.innerHTML = result.highlighted_text || '';
    showResults();
}

async function predictSentiment() {
    const review = reviewText.value.trim();

    if (!review) {
        showError('Please enter a review');
        return;
    }

    if (review.length < 10) {
        showError('Review must be at least 10 characters');
        return;
    }

    hideError();
    hideResults();
    showLoading();
    setButtonState(true);

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ review })
        });

        const result = await response.json();

        hideLoading();
        setButtonState(false);

        if (result.success) {
            displayResults(result);
        } else {
            showError(result.error || 'Prediction failed');
        }
    } catch (error) {
        hideLoading();
        setButtonState(false);
        showError('Connection error');
    }
}

predictButton.addEventListener('click', predictSentiment);

reviewText.addEventListener('keydown', function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        predictSentiment();
    }
});

clearButton.addEventListener('click', function () {
    reviewText.value = '';
    hideError();
    hideResults();
    resetResultView();
    reviewText.focus();
});

sampleButtons.forEach((button) => {
    button.addEventListener('click', function () {
        reviewText.value = this.dataset.sample || '';
        reviewText.focus();
        hideError();
    });
});

document.addEventListener('DOMContentLoaded', function () {
    reviewText.focus();
    resetResultView();
});