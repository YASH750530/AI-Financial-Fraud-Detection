
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("outputs/fraud_model.pkl")
scaler = joblib.load("outputs/scaler.pkl")

# Original training feature order
FEATURE_COLUMNS = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = {
            col: float(request.form[col])
            for col in FEATURE_COLUMNS
        }

        input_data = pd.DataFrame(
            [values],
            columns=FEATURE_COLUMNS
        )

        # Apply the same scaling used during training
        input_data[["Amount", "Time"]] = scaler.transform(
            input_data[["Amount", "Time"]]
        )

        # AI Prediction
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            result = "FRAUD TRANSACTION DETECTED!"
        else:
            result = "GENUINE TRANSACTION"

        return render_template(
            "index.html",
            prediction=result
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid numeric values in all fields."
        )


if __name__ == "__main__":
    app.run(debug=True)
