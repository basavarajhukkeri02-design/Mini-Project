#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[ ]:





# In[ ]:


import joblib
model = joblib.load("sentiment_svm_model.pkl")
vectorizer = joblib.load("sentiment_tfidf_vectorizer.pkl")

text = ["I love this product!"]
print(model.predict(vectorizer.transform(text)))


# In[ ]:


from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load("sentiment_svm_model.pkl")
vectorizer = joblib.load("sentiment_tfidf_vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.json["text"]
    pred = model.predict(vectorizer.transform([text]))[0]
    return jsonify({"sentiment": str(pred)})

if __name__ == "__main__":
    app.run(debug=True)


# In[ ]:




