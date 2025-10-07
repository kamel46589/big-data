import re
import nltk
import pickle
import os
import sys
from kafka import KafkaConsumer
from json import loads
from pymongo import MongoClient

# ============================================================
# MongoDB Setup
# ============================================================
try:
    client = MongoClient('localhost', 27017)
    db = client['bigdata_project']
    collection = db['tweets']
    print("✅ Connected to MongoDB successfully.")
except Exception as e:
    print(f"❌ MongoDB connection error: {e}")
    sys.exit(1)

# ============================================================
# NLTK Setup
# ============================================================
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)


# ============================================================
# Model Detection Logic
# ============================================================
def find_model_file(possible_paths):
    """
    Check multiple locations for the model file.
    Returns the first valid file path found.
    """
    for path in possible_paths:
        if os.path.isdir(path):
            print(f"⚠️ Found a directory instead of a file at: {path}")
            continue
        if os.path.exists(path):
            print(f"✅ Found model at: {path}")
            return path
    return None


# All possible model paths (check these in order)
possible_model_paths = [
    r"C:\models\logistic_regression_model.pkl",
    r"C:\Users\ouesl\Desktop\projet\Real-Time-Twitter-Sentiment-Analysis\Kafka-PySpark\logistic_regression_model.pkl",
    r"C:\Users\ouesl\Desktop\projet\Real-Time-Twitter-Sentiment-Analysis\Django-Dashboard\logistic_regression_model.pkl",
    r"C:\Users\ouesl\Desktop\projet\Real-Time-Twitter-Sentiment-Analysis\ML PySpark Model\logistic_regression_model.pkl",
]

model_path = find_model_file(possible_model_paths)

if not model_path:
    print("❌ No valid .pkl model file found in known directories.")
    print("👉 Please re-train your model or move it to C:\\models.")
    sys.exit(1)

# ============================================================
# Model Loading
# ============================================================
try:
    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)
    print(f"✅ Model loaded successfully from: {model_path}")
except PermissionError:
    print(f"❌ Permission denied when reading {model_path}")
    print("👉 Try running this script as administrator or move the model to C:\\models")
    sys.exit(1)
except Exception as e:
    print(f"❌ Failed to load Pickle model: {e}")
    sys.exit(1)


# ============================================================
# Text Cleaning
# ============================================================
def clean_text(text):
    """Clean and normalize tweet text."""
    if not text:
        return ""
    text = re.sub(r'https?://\S+|www\.\S+|\.com\S+|youtu\.be/\S+', '', text)
    text = re.sub(r'(@|#)\w+', '', text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ============================================================
# Sentiment Labels
# ============================================================
class_index_mapping = {
    0: "Negative",
    1: "Positive",
    2: "Neutral",
    3: "Irrelevant"
}

# ============================================================
# Kafka Consumer
# ============================================================
try:
    consumer = KafkaConsumer(
        'numtest',
        bootstrap_servers=['localhost:9092'],
        auto_offset_reset='earliest',
        enable_auto_commit=True,
        group_id='my-group',
        value_deserializer=lambda x: loads(x.decode('utf-8'))
    )
    print("✅ Connected to Kafka successfully. Listening to topic 'numtest'...")
except Exception as e:
    print(f"❌ Kafka connection error: {e}")
    sys.exit(1)

# ============================================================
# Main Consumer Loop
# ============================================================
print("🚀 Listening for tweets... (Press Ctrl + C to stop)\n")

try:
    for message in consumer:
        try:
            # Extract tweet text
            tweet_data = message.value
            tweet = tweet_data[-1] if isinstance(tweet_data, list) and len(tweet_data) > 0 else str(tweet_data)
            clean_tweet = clean_text(tweet)

            if not clean_tweet:
                continue

            # Predict sentiment
            prediction = pipeline.predict([clean_tweet])[0]
            sentiment_label = class_index_mapping.get(int(prediction), "Unknown")

            # Display info
            print("🗨️  Original Tweet:", tweet)
            print("🧹 Cleaned Tweet:", clean_tweet)
            print("🎯 Prediction:", prediction)
            print("💬 Sentiment:", sentiment_label)
            print("-" * 60)

            # Save to MongoDB
            collection.insert_one({
                "tweet": tweet,
                "cleaned_tweet": clean_tweet,
                "predicted_label": sentiment_label
            })

        except Exception as e:
            print(f"⚠️ Error processing message: {e}")
            continue

except KeyboardInterrupt:
    print("\n🛑 Stopped by user. Exiting gracefully...")
    consumer.close()
    client.close()
    sys.exit(0)
