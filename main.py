from flask import Flask, render_template, request, redirect, url_for, flash
import pickle
import numpy as np
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Change this to a secure secret key

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

model = pickle.load(open("loan_model.pkl", "rb"))

# Simple User class
class User(UserMixin):
    def __init__(self, id):
        self.id = id

@login_manager.user_loader
def load_user(user_id):
    return User(user_id)

@app.route("/")
@login_required
def home():
    return render_template("index.html")

@app.route("/login", methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        # Simple authentication (replace with proper authentication)
        if username == 'admin' and password == 'password':
            user = User(username)
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password')

    return render_template('login.html')

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


@app.route("/predict", methods=["POST"])
@login_required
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