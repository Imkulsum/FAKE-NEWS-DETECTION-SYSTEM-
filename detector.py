import pandas as pd
import nltk
import os
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from textblob import TextBlob

# Set NLTK data path explicitly
nltk_data_path = r"C:\Users\imkul\AppData\Roaming\nltk_data"
if nltk_data_path not in nltk.data.path:
    nltk.data.path.append(nltk_data_path)

# Flag to track if sentiment analysis resources are available
sentiment_resources_available = True

# Ensure NLTK data is available for specific features
def ensure_nltk_data(required_resources, feature_name="NLTK"):
    global sentiment_resources_available
    missing_resources = []
    
    # Adjust resource paths for verification
    for resource in required_resources:
        try:
            # Special case for resources like averaged_perceptron_tagger
            if resource == 'averaged_perceptron_tagger':
                path = 'taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle'
            elif resource.startswith('punkt'):
                path = f'tokenizers/{resource}'
            else:
                path = f'corpora/{resource}'
            
            resource_path = nltk.data.find(path)
            print(f"Found {resource} at: {resource_path}")
            if not os.path.exists(resource_path):
                missing_resources.append(resource)
        except LookupError:
            missing_resources.append(resource)
    
    # Attempt to download missing resources
    if missing_resources:
        print(f"Missing NLTK resources for {feature_name}: {missing_resources}. Attempting to download...")
        try:
            for resource in missing_resources:
                print(f"Downloading NLTK resource: {resource}")
                nltk.download(resource, download_dir=nltk_data_path, quiet=False)
        except Exception as e:
            print(
                f"Failed to download NLTK resources for {feature_name}: {missing_resources}. "
                f"Error: {e}. Ensure you have an internet connection and write permissions to {nltk_data_path}."
            )
            if feature_name == "sentiment analysis":
                sentiment_resources_available = False
            return False
    
    # Verify resources exist after download attempt
    for resource in required_resources:
        try:
            if resource == 'averaged_perceptron_tagger':
                path = 'taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle'
            elif resource.startswith('punkt'):
                path = f'tokenizers/{resource}'
            else:
                path = f'corpora/{resource}'
            
            resource_path = nltk.data.find(path)
            if not os.path.exists(resource_path):
                print(f"NLTK resource '{resource}' not found at {resource_path} after download attempt.")
                if feature_name == "sentiment analysis":
                    sentiment_resources_available = False
                return False
        except LookupError:
            print(f"NLTK resource '{resource}' could not be located after download attempt.")
            if feature_name == "sentiment analysis":
                sentiment_resources_available = False
            return False
    return True

# Initialize stopwords (required for fake news detection)
try:
    ensure_nltk_data(['punkt', 'punkt_tab', 'stopwords'], feature_name="fake news detection")
    stop_words = set(stopwords.words('english'))
except Exception as e:
    print(f"Failed to initialize NLTK stopwords: {e}")
    stop_words = set()  # Fallback to empty set to allow fake news detection to proceed

# Initialize resources for sentiment analysis
try:
    ensure_nltk_data(['averaged_perceptron_tagger', 'brown'], feature_name="sentiment analysis")
    # Test sentiment analysis to confirm resources are usable
    test_blob = TextBlob("Testing sentiment analysis")
    _ = test_blob.sentiment  # Trigger resource loading
    print("Sentiment analysis resources verified successfully.")
except Exception as e:
    print(f"Sentiment analysis disabled due to missing resources: {e}")
    sentiment_resources_available = False

# Load and preprocess data
def load_data(fake_path='fake.csv.xls', true_path='true.csv.xls'):
    try:
        print(f"Current working directory: {os.getcwd()}")
        print(f"Looking for fake.csv at: {os.path.abspath(fake_path)}")
        print(f"Looking for true.csv at: {os.path.abspath(true_path)}")

        try:
            fake = pd.read_csv(fake_path)
            true = pd.read_csv(true_path)
        except pd.errors.ParserError:
            print("CSV parsing failed, attempting to read as Excel...")
            fake = pd.read_excel(fake_path)
            true = pd.read_excel(true_path)
        
        fake['label'] = 0
        true['label'] = 1
        data = pd.concat([fake, true], ignore_index=True)
        data = data[['title', 'label']].dropna()
        return data
    except FileNotFoundError as e:
        raise Exception(f"Dataset files not found. Ensure {fake_path} and {true_path} are in the project folder. Error: {e}")
    except Exception as e:
        raise Exception(f"Error loading dataset: {e}. Check if files are valid CSV or Excel format.")

def preprocess_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Train model
def train_model(data):
    data['title'] = data['title'].apply(preprocess_text)
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(data['title']).toarray()
    y = data['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Fake', 'Real'])
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print("Classification Report:\n", report)
    
    return model, vectorizer

# Prediction function with sentiment analysis
def predict_fake_news(text, model, vectorizer):
    if not text.strip():
        return "Invalid input: Empty text", 0.0, "Neutral"
    processed_text = preprocess_text(text)
    vectorized_text = vectorizer.transform([processed_text]).toarray()
    prediction_proba = model.predict_proba(vectorized_text)[0]
    prediction = model.predict(vectorized_text)[0]
    label = "Real" if prediction == 1 else "Fake"
    confidence = prediction_proba[prediction] * 100

    # Perform sentiment analysis if resources are available
    sentiment = "Unavailable"
    if sentiment_resources_available:
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            if polarity > 0:
                sentiment = "Positive"
            elif polarity < 0:
                sentiment = "Negative"
            else:
                sentiment = "Neutral"
        except Exception as e:
            print(f"Sentiment analysis failed: {e}")
            sentiment = "Error"

    return label, confidence, sentiment

# Initialize model and vectorizer
try:
    data = load_data()
    model, vectorizer = train_model(data)
except Exception as e:
    print(f"Initialization failed: {e}")