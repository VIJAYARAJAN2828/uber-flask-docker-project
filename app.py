import numpy as np
import pandas as pd
from app import Flask, request, render_template
import math
import pickle


app = Flask(__name__)
model2 = pickle.load(open('uber_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    featues = [float(x) for x in request.form.values()]
    final_features = [np.array(featues)]
    prediction = model2.predict(final_features)
    output = round(prediction[0], 2)
    return render_template('index.html', prediction_text='The No of weekly rides : {}'.format(output)) 


if __name__ == "__main__":
    app.run(debug=True)