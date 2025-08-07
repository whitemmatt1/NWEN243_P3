from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# load the model and vectorizer
model = joblib.load('sentiment_model.joblib')
vectorizer = joblib.load('vectorizer.joblib')

@app.route('/predict', methods = ['POST'])
def predict():
	data = request.json
	text = data['text']

	# vectorize the input text
	text_vectorized = vectorizer.transform([text])

	# make prediction
	preciction = model.predict(text_vectorized)

	# convert prediction to sentiment
	sentiment = "Positive" if prediction[0] == 1 else "Negative"

	return jsonify({'sentiment': sentiment})


if __name__ == '__main__':
	app.run(host = '0.0.0.0', port = 32000)
 

