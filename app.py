from flask import Flask,render_template,request
import numpy as np
import pickle

app = Flask(__name__)
import pickle
# Save model
with open('rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)
# Save scaler
with open('scaler.pkl', 'rb') as f:
    scalar=pickle.load(f)
# Save imputer
with open('imputer.pkl', 'rb') as f:
    fill_zeros = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')



@app.route('/predict', methods=['POST'])
def predict():
    try:
        field_names = [
            'num_preg', 'glucose_conc', 'diastolic_bp',
            'insulin', 'bmi', 'diab_pred', 'age', 'skin'
        ]

        form_data = {
            field: request.form.get(field, '').strip()
            for field in field_names
        }

        if any(value == '' for value in form_data.values()):
            raise ValueError("Please fill in all fields.")

        features = [float(form_data[field]) for field in field_names]

        if not np.all(np.isfinite(features)):
            raise ValueError("Please enter valid numerical values.")

        input_array = np.array(features).reshape(1, -1)

        input_array = fill_zeros.transform(input_array)
        input_array = scalar.transform(input_array)

        prediction = rf_model.predict(input_array)

        result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"

        return render_template(
            'index.html',
            prediction_text=f'Prediction: {result}',
            form_data=form_data
        )

    except (ValueError, TypeError) as e:
        return render_template(
            'index.html',
            prediction_text=f'Error: {str(e)}',
            form_data=request.form
        )

if __name__ == '__main__':
    app.run(debug=True)