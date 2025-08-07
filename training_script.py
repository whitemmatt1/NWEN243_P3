import pandas as pd
from datasets import load_dataset 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.test import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# loads the imdb dataset
dataset = load_dataset("imdb")

# converts the dataset to a pandas datafram
train_df = pd.DataFrame(dataset['train'])
test_df = pd.DataFrame(dataset['test'])

# combine train and test for simplicity 
df = pd.concat([train_df, test_df], axis = 0, ignore_index = True)

# display the first few rows
print(df.head())

#split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size = 0.2, random_state = 42)

# convert text to numerical features using bag-of-words
vectorizer = CountVectorizer(max_features = 5000) # limit to top 5000
x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.fit_transform(x_test)

# train a logistic regression model
model = LogisticRegression(random_state = 42, max_iter = 1000)
model.fit(x_train_vectorized, y_train)

# make predictions on the test set
y_pred = model.predict(x_test_vectorized)

# evaluate the model
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("\nClassification Report: ")
print(classification_report(y_test, y_pred))

# function to predict sentiment
def predict_sentiment(text):
	# vectorize the input text
	text_vectorized = vectorizer.transform([text])
	# predict the sentiment
	prediction = model.predict(text_vectorized)
	# return the sentitment label
	return "Positive" if prediction[0] == 1 else "Negative"

# test the model with some example reviews
print("\nTesting the model: ")
print("Sentiment: ", predict_sentiment("This movie was fantastic! I really enjoyed it."))
print("Sentiment: ", predict_sentiment("I didn't like this film at all. It was boring and poorly acted."))


# save the model and vectorizer
joblib.dump(model, 'sentiment_model.joblib')
joblib.dump(vectorizer, 'vectorizer.joblib')
print("\nModel and Vectorizer savid in local directory.")

# demonstrate loading and using the saved model
loaded_model = joblib.load('sentiment_model.joblib')
loaded_vectorizer = joblib.load('vectorizer.joblib')

print("\nTesting the loaded model: ")

def predict_sentiment_loaded(text):
	text_vectorized = loaded_vectorizer.transform([text])
	prediction = loaded_model.predict(text_vectorized)
	return "Positive" if prediction[0] == 1 else "Negative"

print("Sentiment: ", predict_sentiment_loaded("A great watch! Highly recommended."))
print("Sentiment: ", predict_sentiment_loaded("Don't waste your time on this one."))