import os
import re
import nltk
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

# ============================================================
# ENVIRONMENT FIX for Spark + Hadoop on Windows
# ============================================================
os.environ["JAVA_HOME"] = "C:\\Program Files\\Java\\jdk-17.0.2"
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["SPARK_HOME"] = "C:\\spark"
os.environ["hadoop.home.dir"] = os.environ["HADOOP_HOME"]
os.environ["PATH"] += f";{os.environ['HADOOP_HOME']}\\bin;{os.environ['JAVA_HOME']}\\bin"

# Disable NativeIO (Linux-only)
os.environ["spark.hadoop.io.nativeio.disable"] = "true"
os.environ["spark.hadoop.fs.impl.disable.cache"] = "true"

# ============================================================
# NLTK Setup
# ============================================================
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# ============================================================
# Spark Session
# ============================================================
spark = (
    SparkSession.builder
    .appName("ClassifyTweets")
    .config("spark.hadoop.io.nativeio.disable", "true")
    .config("spark.hadoop.fs.impl.disable.cache", "true")
    .getOrCreate()
)

print("✅ Spark session initialized successfully.")

# ============================================================
# Model Path (🧠 Fixed absolute path)
# ============================================================
MODEL_PATH = r"C:\Users\ouesl\Desktop\projet\Real-Time-Twitter-Sentiment-Analysis\Django-Dashboard\ML_PySpark_Model\logistic_regression_model.pkl"
print(f"🔍 Trying to load model from: {MODEL_PATH}")

# ============================================================
# Load Model
# ============================================================
try:
    pipeline = PipelineModel.load(MODEL_PATH)
    print(f"✅ Spark ML model loaded successfully from: {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    pipeline = None

# ============================================================
# Text Cleaning
# ============================================================
def clean_text(text):
    if text:
        text = re.sub(r'https?://\S+|www\.\S+|S+\.com\S+|youtu\.be/\S+', '', text)
        text = re.sub(r'(@|#)\w+', '', text)
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    return ''

# ============================================================
# Prediction Mapping
# ============================================================
class_index_mapping = {
    0: "Negative",
    1: "Positive",
    2: "Neutral",
    3: "Irrelevant"
}

# ============================================================
# Classify Function
# ============================================================
def classify_text(text: str):
    if pipeline is None:
        raise Exception("⚠️ Model pipeline not loaded. Check path or permissions.")

    preprocessed_tweet = clean_text(text)
    data = [(preprocessed_tweet,)]
    data_df = spark.createDataFrame(data, ["Text"])

    try:
        processed = pipeline.transform(data_df)
        prediction = processed.collect()[0][6]  # prediction column
    except Exception as e:
        print(f"⚠️ Spark processing error: {e}")
        raise e

    sentiment = class_index_mapping.get(int(prediction), "Unknown")

    print("→ Tweet:", text)
    print("→ Cleaned:", preprocessed_tweet)
    print("→ Prediction:", prediction)
    print("→ Sentiment:", sentiment)
    print("/" * 60)

    return sentiment