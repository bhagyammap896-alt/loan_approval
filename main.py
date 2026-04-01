from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("loan_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    Gender = request.form["Gender"]
    Married = request.form["Married"]
    Dependents = request.form["Dependents"]
    Education = request.form["Education"]
    Self_Employed = request.form["Self_Employed"]
    ApplicantIncome = float(request.form["ApplicantIncome"])
    CoapplicantIncome = float(request.form["CoapplicantIncome"])
    LoanAmount = float(request.form["LoanAmount"])
    Loan_Amount_Term = float(request.form["Loan_Amount_Term"])
    Credit_History = float(request.form["Credit_History"])
    Property_Area = request.form["Property_Area"]

    # Convert text to numbers
    Gender = 1 if Gender == "Male" else 0
    Married = 1 if Married == "Yes" else 0

    if Dependents == "3+":
        Dependents = 3
    else:
        Dependents = int(Dependents)

    Education = 0 if Education == "Graduate" else 1
    Self_Employed = 1 if Self_Employed == "Yes" else 0

    if Property_Area == "Urban":
        Property_Area = 2
    elif Property_Area == "Semiurban":
        Property_Area = 1
    else:
        Property_Area = 0

    features = np.array([[Gender, Married, Dependents, Education,
                          Self_Employed, ApplicantIncome,
                          CoapplicantIncome, LoanAmount,
                          Loan_Amount_Term, Credit_History,
                          Property_Area]])

    prediction = model.predict(features)

    if prediction[0] == 0:
        result = "✅ Loan Approved"
    else:
        result = "❌ Loan Rejected"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)