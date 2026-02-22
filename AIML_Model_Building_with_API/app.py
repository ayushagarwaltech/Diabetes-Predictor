from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

# Load saved model and scaler
model = pickle.load(open('diabetes_model1.pkl', 'rb'))
scaler = pickle.load(open('scaler1.pkl', 'rb'))

# Initialize Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index1.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        values = [
            float(request.form['Pregnancies']),
            float(request.form['Glucose']),
            float(request.form['BloodPressure']),
            float(request.form['SkinThickness']),
            float(request.form['Insulin']),
            float(request.form['BMI']),
            float(request.form['DiabetesPedigreeFunction']),
            float(request.form['Age'])
        ]

        input_data = np.array(values).reshape(1, -1)
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        
        result = "Diabetic" if prediction == 1 else "Non-Diabetic"
        return render_template("index1.html", prediction_text='Prediction = {}'.format(result))
    
    except Exception as e:
        return render_template("index1.html", prediction_text=f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)
