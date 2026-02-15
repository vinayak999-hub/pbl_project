from flask import Flask, render_template, request
import re

app = Flask(__name__)

# List of hate words
hate_words = [
    "hate", "stupid", "idiot", "dumb", "loser",
    "useless", "pathetic", "trash", "fool",
    "ugly", "worthless", "nonsense", "shut up"
]

def check_hate(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)

    for word in hate_words:
        if word in text:
            return "🚨 Hate Speech Detected"
    
    return "✅ Safe Text"

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form['text']
    result = check_hate(user_input)
    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)