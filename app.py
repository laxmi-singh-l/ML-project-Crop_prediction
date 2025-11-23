import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle

# Initialize the flask App
flask_app = Flask(__name__, template_folder='template')

# Load the model
try:
    model = pickle.load(open('model.pkl', 'rb'))
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@flask_app.route('/')
def home():
    return render_template('index.html')

@flask_app.route('/pridict', methods=['POST'])
def pridict():
    '''
    For rendering results on HTML GUI
    '''
    if model is None:
        return render_template('index.html', pridiction_text='Error: Model not loaded.')

    try:
        int_features = [float(x) for x in request.form.values()]
        final_features = [np.array(int_features)]
        prediction = model.predict(final_features)
        output = prediction[0]
        return render_template('index.html', pridiction_text='Recommended Crop should be {}'.format(output))
    except Exception as e:
        return render_template('index.html', pridiction_text='Error during prediction: {}'.format(str(e)))

if __name__ == "__main__":
    flask_app.run(debug=True)
