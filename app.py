# import all the nessessary libraries

from flask import Flask, render_template, request, redirect, url_for   
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import re 

# create an object, secret key
app=Flask(__name__)
app.secret_key = 'foodelivery'



# load the model
model = joblib.load('models/linear_model.pkl')
encoder = joblib.load('models/label_encoder.pkl')
scaler=joblib.load("models/scaler.pkl")

columns=joblib.load("models/model_columns.pkl")




# create a route for the home page
@app.route('/')
def index():
    return render_template('index.html')



@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/methodology')
def methodology():
    return render_template('methodology.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():

    prediction = None

    if request.method == 'POST':

        distance = float(request.form['distance'])
        t_level = request.form['t_level']
        p_time = int(request.form['p_time'])
        experience = float(request.form['experience'])
        weather = request.form['weather']
        time = request.form['time']
        vehicle = request.form['vehicle']

        # Create dictionary with all columns = 0
        input_col = {col: 0 for col in columns}

        # Fill numeric values
        input_col['Distance_km'] = distance
        input_col['Preparation_Time_min'] = p_time
        input_col['Courier_Experience_yrs'] = experience

        # Encode Traffic Level
        input_col['Traffic_Level'] = encoder.transform([t_level])[0]

        # Weather encoding
        input_col[f'Weather_{weather}'] = 1

        # Time of Day encoding
        input_col[f'Time_of_Day_{time}'] = 1

        # Vehicle Type encoding
        input_col[f'Vehicle_Type_{vehicle}'] = 1

        # Convert into DataFrame
        input_df = pd.DataFrame([input_col])

        # Ensure correct column order
        input_df = input_df[columns]

        # Apply scaler
        input_df = scaler.transform(input_df)

        # Predict
        pred = model.predict(input_df)[0]

        prediction = round(pred, 2)

    return render_template('predict.html', prediction=prediction)



# create server and run the app
if __name__ == '__main__':
    app.run(debug=True, port=2026)







                    