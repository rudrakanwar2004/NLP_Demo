// ===== SENTIMENT ANALYSIS JAVASCRIPT ===== 
// This file handles user interactions and API calls

// DOM Elements
const movieSelect = document.getElementById('movieSelect');
const reviewText = document.getElementById('reviewText');
const predictButton = document.getElementById('predictButton');
const loadingSpinner = document.getElementById('loadingSpinner');
const resultsContainer = document.getElementById('resultsContainer');
const errorMessage = document.getElementById('errorMessage');
const movieInfo = document.getElementById('movieInfo');


// ===== EVENT LISTENERS =====

// Movie selection changed
movieSelect.addEventListener('change', function() {
    const movieId = this.value;
    
    if (movieId) {
        // Load and display movie details
        loadMovieDetails(movieId);
    } else {
        // Hide movie info if no movie selected
        movieInfo.style.display = 'none';
    }
});


// Predict button clicked
predictButton.addEventListener('click', function() {
    predictSentiment();
});


// Allow prediction with Enter key in textarea
reviewText.addEventListener('keydown', function(event) {
    // Ctrl+Enter or Cmd+Enter to submit
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        predictSentiment();
    }
});


// ===== FUNCTIONS =====

/**
 * Load movie details from server
 * 
 * @param {number} movieId - Movie ID to load
 */
function loadMovieDetails(movieId) {
    // Fetch movie details from API
    fetch(`/api/movie/${movieId}`)
        .then(response => response.json())
        .then(data => {
            // Display movie information
            document.getElementById('movieTitle').textContent = data.title;
            document.getElementById('movieYear').textContent = data.year;
            document.getElementById('movieRating').textContent = data.rating.toFixed(1);
            
            // Show movie info section with animation
            movieInfo.style.display = 'block';
            movieInfo.style.animation = 'slideDown 0.5s ease-in';
        })
        .catch(error => {
            console.error('Error loading movie:', error);
            showError('Could not load movie details');
        });
}


/**
 * Make prediction API call
 * 
 * Steps:
 * 1. Validate review text
 * 2. Show loading spinner
 * 3. Send to server
 * 4. Display results
 */
function predictSentiment() {
    // Get review text
    const review = reviewText.value.trim();
    
    // Validate
    if (!review) {
        showError('Please enter a review');
        return;
    }
    
    if (review.length < 10) {
        showError('Review must be at least 10 characters long');
        return;
    }
    
    // Show loading and hide results
    hideResults();
    showLoading();
    hideError();
    
    // Prepare data
    const data = {
        review: review,
        movie_id: movieSelect.value
    };
    
    // Send prediction request
    fetch('/api/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(data)
    })
    .then(response => response.json())
    .then(result => {
        hideLoading();
        
        if (result.success) {
            // Display prediction results
            displayResults(result);
        } else {
            // Show error message from server
            showError(result.error || 'Prediction failed');
        }
    })
    .catch(error => {
        hideLoading();
        console.error('Error:', error);
        showError('Connection error. Please try again.');
    });
}


/**
 * Display prediction results
 * 
 * @param {object} result - Result from server
 */
function displayResults(result) {
    const sentiment = result.sentiment;
    const overall_sentiment = result.overall_sentiment || result.sentiment; // Use overall_sentiment if available
    const confidence = result.confidence;
    
    // Display sentiment with emoji and color
    const sentimentDisplay = document.getElementById('sentimentDisplay');
    let borderColor = '#27ae60';
    
    if (overall_sentiment === 'positive') {
        sentimentDisplay.innerHTML = `
            <span class="sentiment-label positive">
                😊 POSITIVE
            </span>
        `;
        borderColor = '#27ae60';
    } else if (overall_sentiment === 'negative') {
        sentimentDisplay.innerHTML = `
            <span class="sentiment-label negative">
                😞 NEGATIVE
            </span>
        `;
        borderColor = '#e74c3c';
    } else if (overall_sentiment === 'neutral') {
        sentimentDisplay.innerHTML = `
            <span class="sentiment-label neutral">
                😐 NEUTRAL / MIXED
            </span>
        `;
        borderColor = '#f39c12';
    }
    
    document.getElementById('sentimentCard').style.borderLeft = `5px solid ${borderColor}`;
    
    // Display confidence bar
    const confidencePercent = Math.min(confidence * 100, 100);
    const confidenceFill = document.getElementById('confidenceFill');
    confidenceFill.style.width = confidencePercent + '%';
    document.getElementById('confidenceText').innerHTML = 
        `Confidence: <strong>${confidencePercent.toFixed(1)}%</strong>`;
    
    // Display positive words
    displayWordList('positiveWordsList', result.positive_words, 'positive');
    document.getElementById('positiveCount').textContent = result.positive_count;
    
    // Display negative words
    displayWordList('negativeWordsList', result.negative_words, 'negative');
    document.getElementById('negativeCount').textContent = result.negative_count;
    
    // Display highlighted text
    document.getElementById('highlightedReview').innerHTML = result.highlighted_text;
    
    // Show results with animation
    showResults();
}


/**
 * Display word list
 * 
 * @param {string} containerId - ID of container element
 * @param {array} words - List of words to display
 * @param {string} type - 'positive' or 'negative'
 */
function displayWordList(containerId, words, type) {
    const container = document.getElementById(containerId);
    
    if (words.length === 0) {
        container.innerHTML = '<p style="color: #999; font-style: italic;">No words found</p>';
        return;
    }
    
    // Create word tags
    const wordTags = words.map(word => 
        `<span class="word-tag">${word}</span>`
    ).join('');
    
    container.innerHTML = wordTags;
}


/**
 * Show loading spinner
 */
function showLoading() {
    loadingSpinner.style.display = 'block';
    loadingSpinner.style.animation = 'fadeIn 0.5s ease-in';
}


/**
 * Hide loading spinner
 */
function hideLoading() {
    loadingSpinner.style.display = 'none';
}


/**
 * Show results container
 */
function showResults() {
    resultsContainer.style.display = 'block';
    resultsContainer.style.animation = 'fadeIn 0.6s ease-in';
    
    // Scroll to results
    setTimeout(() => {
        resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
}


/**
 * Hide results container
 */
function hideResults() {
    resultsContainer.style.display = 'none';
}


/**
 * Show error message
 * 
 * @param {string} message - Error message to display
 */
function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
    errorMessage.style.animation = 'slideDown 0.5s ease-in';
}


/**
 * Hide error message
 */
function hideError() {
    errorMessage.style.display = 'none';
}


// ===== INITIALIZATION =====

// Run when page loads
document.addEventListener('DOMContentLoaded', function() {
    console.log('✓ Sentiment analysis page loaded');
    
    // Set initial focus
    reviewText.focus();
    
    // Add keyboard shortcut hint
    reviewText.title = 'Tip: Press Ctrl+Enter to analyze';
});


// ===== UTILITY FUNCTIONS =====

/**
 * Format number with commas
 * 
 * @param {number} num - Number to format
 * @returns {string} Formatted number
 */
function formatNumber(num) {
    return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}


/**
 * Debounce function for performance
 * 
 * @param {function} func - Function to debounce
 * @param {number} delay - Delay in milliseconds
 * @returns {function} Debounced function
 */
function debounce(func, delay) {
    let timeoutId;
    return function(...args) {
        clearTimeout(timeoutId);
        timeoutId = setTimeout(() => func(...args), delay);
    };
}
