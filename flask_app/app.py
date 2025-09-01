from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)
model = joblib.load("Crop_recommendation_model.sav")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        # Receive inputs as float numbers from form
        features = [
            float(request.form.get("N")),
            float(request.form.get("P")),
            float(request.form.get("K")),
            float(request.form.get("temperature")),
            float(request.form.get("humidity")),
            float(request.form.get("ph")),
            float(request.form.get("rainfall"))
        ]
        prediction = model.predict([features])[0]
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
