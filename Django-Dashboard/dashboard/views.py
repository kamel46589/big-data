from django.shortcuts import render
from pymongo import MongoClient
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import Counter
import os
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# ============================================================
# NLTK setup
# ============================================================
nltk.download('punkt')
nltk.download('stopwords')

# ============================================================
# MongoDB connection
# ============================================================
client = MongoClient('mongodb://localhost:27017/')
db = client['bigdata_project']

# ============================================================
# Text Cleaning and Preprocessing
# ============================================================
def clean_text(text):
    """Clean tweet text by removing URLs, mentions, punctuation, and extra spaces."""
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'\b@\w+\b', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = text.lower().strip()
    return text


def preprocess_text(text):
    """Tokenize text and remove stopwords."""
    text = clean_text(text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return filtered_tokens


# ============================================================
# Sentiment Classes
# ============================================================
class_list = ['Negative', 'Positive', 'Neutral', 'Irrelevant']

# ============================================================
# Word Frequency Plot
# ============================================================
def plot_word_frequencies_per_class(data):
    """
    Generate a bar chart of the most common words per sentiment class.
    Works even if prediction key is missing.
    """
    result_tuples = []
    for d in data:
        tweet = d.get('tweet', '')
        prediction = d.get('prediction') or d.get('predicted_label', 'Irrelevant')
        result_tuples.append((tweet, prediction))

    static_folder = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        'BigDataProject', 'static', 'imgs'
    )

    all_words_per_class = {class_label: [] for class_label in class_list}
    color_map = {
        'Negative': 'red',
        'Positive': 'blue',
        'Neutral': 'green',
        'Irrelevant': 'purple'
    }

    plt.figure(figsize=(12, 8))

    for tweet, prediction in result_tuples:
        if prediction not in all_words_per_class:
            continue
        all_words_per_class[prediction].extend(preprocess_text(tweet))

    for class_label, class_words in all_words_per_class.items():
        word_freq = Counter(class_words)
        top_words = dict(word_freq.most_common(5))
        df = pd.DataFrame(list(top_words.items()), columns=['Word', 'Frequency'])
        plt.bar(
            df['Word'] + f' ({class_label})',
            df['Frequency'],
            color=color_map[class_label],
            alpha=0.7,
            label=class_label
        )

    plt.xlabel('Words')
    plt.ylabel('Frequency')
    plt.legend()
    plt.xticks(rotation=70)
    plt.tight_layout()

    plot_path = os.path.join(static_folder, 'Word_Frequencies_for_all_classes.png')
    plt.savefig(plot_path)
    plt.close()


# ============================================================
# Dashboard View
# ============================================================
def dashboard(request):
    """Main dashboard view showing tweet counts and sentiment stats."""
    data = list(db.tweets.find())  # Fetch all documents
    len_data = len(data)
    print("len_data:", len_data)

    if len_data == 0:
        return render(request, 'dashboard/index.html', {'len_data': len_data})

    # Initialize sentiment counters
    sentiment_counts = {label: 0 for label in class_list}

    # Count each sentiment safely
    for entry in data:
        label = entry.get('prediction') or entry.get('predicted_label')
        if label in sentiment_counts:
            sentiment_counts[label] += 1
        else:
            print(f"⚠️ Unknown label found in MongoDB: {label}")

    # Calculate percentage rates
    sentiment_rates = {
        label: round((count / len_data) * 100, 2)
        for label, count in sentiment_counts.items()
    }

    # Generate word frequency plot
    plot_word_frequencies_per_class(data)

    # Render template
    context = {
        'data': data,
        'len_data': len_data,
        'sentiment_rates': sentiment_rates,
        'sentiment_counts': sentiment_counts,
    }
    return render(request, 'dashboard/index.html', context)


# ============================================================
# Classify View (Manual Text Input)
# ============================================================
def classify(request):
    """Allows manual text classification via web form."""
    error = False
    error_text = ""
    prediction = ""
    text = ""

    if request.method == 'POST':
        text = request.POST.get('text', '').strip()
        if text:
            try:
                from .consumer_user import classify_text
                prediction = classify_text(text)
            except Exception as e:
                error = True
                error_text = f"⚠️ Classification error: {e}"
        else:
            error = True
            error_text = "⚠️ The text is empty! Please enter some content."

    context = {
        "error": error,
        "error_text": error_text,
        "prediction": prediction,
        "text": text,
        "text_len": len(text)
    }

    print(context)
    return render(request, 'dashboard/classify.html', context)