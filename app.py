from flask import Flask, request, render_template
from detector import predict_fake_news, model, vectorizer
import requests

app = Flask(__name__)

prediction_history = []
prediction_count = 0
fake_count = 0
real_count = 0
NEWS_API_KEY = '6cae20acb89941f98422c14ffb01e0a6'

RELIABLE_SOURCES = [
    {"name": "Reuters", "url": "https://www.reuters.com", "description": "Neutral, fact-driven global news."},
    {"name": "Associated Press", "url": "https://www.apnews.com", "description": "Neutral wire service with high factual reporting."},
    {"name": "BBC News", "url": "https://www.bbc.com/news", "description": "Balanced, publicly funded journalism."},
    {"name": "NPR", "url": "https://www.npr.org", "description": "In-depth, non-profit journalism."},
    {"name": "PBS NewsHour", "url": "https://www.pbs.org/newshour", "description": "Trusted, publicly funded news."}
]

@app.route('/', methods=['GET', 'POST'])
def home():
    global prediction_history, prediction_count, fake_count, real_count
    news_articles = []
    if request.method == 'POST':
        news_text = request.form.get('news_text', '')
        if news_text.strip():
            prediction, confidence, sentiment = predict_fake_news(news_text, model, vectorizer)
            prediction_count += 1
            if prediction == "Fake":
                fake_count += 1
            else:
                real_count += 1
            prediction_history.insert(0, {"text": news_text, "prediction": prediction, "confidence": confidence, "sentiment": sentiment})
            prediction_history = prediction_history[:5]
            return render_template('results.html', text=news_text, prediction=prediction, confidence=confidence, sentiment=sentiment)
        return render_template('index.html', error="Please enter a valid news headline.", history=prediction_history, news_articles=news_articles, reliable_sources=RELIABLE_SOURCES)
    try:
        response = requests.get(f"https://newsapi.org/v2/top-headlines?country=us&apiKey={NEWS_API_KEY}")
        news_articles = response.json().get('articles', [])[:5]
    except Exception as e:
        print(f"Error fetching news: {e}")
        news_articles = []
    return render_template('index.html', error=None, history=prediction_history, news_articles=news_articles, reliable_sources=RELIABLE_SOURCES)

@app.route('/dashboard')
def dashboard():
    global prediction_count, fake_count, real_count
    return render_template('dashboard.html', prediction_count=prediction_count, fake_count=fake_count, real_count=real_count, history=prediction_history)

if __name__ == '__main__':
    app.run(debug=True)