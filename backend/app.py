from flask import Flask, request, jsonify
import joblib
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load model and scaler from models folder
model = joblib.load("../models/job_placement_model.pkl")
scaler = joblib.load("../models/scaler.pkl")
@app.route("/")
def home():
    return "Placement Prediction API is running"
@app.route('/predict', methods=['POST'])
def predict():

    data = request.json
    df = pd.DataFrame([data])

    # Only the features used during training
    features = [
        "CGPA",
        "Internships",
        "Projects",
        "AptitudeTestScore",
        "SoftSkillsRating",
        "SSC_Marks",
        "HSC_Marks"
    ]

    # Keep only these columns
    df = df[features]

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return jsonify({
        "placement_status": "Placed" if prediction == 1 else "Not Placed",
        "probability_placed": float(probability)
    })
if __name__ == "__main__":
    app.run(debug=True)