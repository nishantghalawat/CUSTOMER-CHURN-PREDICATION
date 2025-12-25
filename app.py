from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("churn_model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        # Get ONLY the 2 features your model was trained on
        tenure = float(request.form["tenure"])
        monthly_charges = float(request.form["monthly_charges"])

        # Model expects 2 features
        input_data = np.array([[tenure, monthly_charges]])

        result = model.predict(input_data)[0]

        prediction = "Customer Will Churn ❌" if result == 1 else "Customer Will Stay ✅"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
