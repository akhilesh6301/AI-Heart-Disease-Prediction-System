from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from flask import send_file
from reportlab.pdfgen import canvas
import os
from flask import Flask, render_template, request, redirect, send_file, session
from database.db import get_db_connection
import joblib

app = Flask(__name__)
app.secret_key = "heart_ai_project"

# Load AI Model
model = joblib.load("models/heart_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Load ECG AI Model
ecg_model = load_model("ecg_model/ecg_model.keras")

# ---------------- HOME ----------------
@app.route('/')
def home():
    return render_template('index.html')


# ---------------- REGISTER ----------------
@app.route('/register', methods=['GET', 'POST'])
def register():

    if request.method == 'POST':

        name = request.form['name']
        email = request.form['email']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO users(name,email,password) VALUES(%s,%s,%s)",
            (name, email, password)
        )

        conn.commit()

        cursor.close()
        conn.close()

        return redirect('/login')

    return render_template('register.html')


# ---------------- LOGIN ----------------
@app.route('/login', methods=['GET', 'POST'])
def login():

    if request.method == 'POST':

        email = request.form['email']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            "SELECT * FROM users WHERE email=%s AND password=%s",
            (email, password)
        )

        user = cursor.fetchone()

        cursor.close()
        conn.close()

        if user:
            return redirect('/dashboard')
        else:
            return "Invalid Email or Password"

    return render_template('login.html')


# ---------------- DASHBOARD ----------------
@app.route('/dashboard')
def dashboard():

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # Total Patients
    cursor.execute("SELECT COUNT(*) AS total FROM patients")
    total_patients = cursor.fetchone()['total']

    # Total Predictions
    cursor.execute("SELECT COUNT(*) AS total FROM predictions")
    total_predictions = cursor.fetchone()['total']

    # High Risk
    cursor.execute("""
        SELECT COUNT(*) AS total
        FROM predictions
        WHERE prediction='HIGH RISK'
    """)
    high_risk = cursor.fetchone()['total']

    # Low Risk
    cursor.execute("""
        SELECT COUNT(*) AS total
        FROM predictions
        WHERE prediction='LOW RISK'
    """)
    low_risk = cursor.fetchone()['total']

    # Normal ECG
    cursor.execute("""
     SELECT COUNT(*) AS total
     FROM predictions
     WHERE ecg_result='✅ Normal ECG'
    """)

    normal_ecg = cursor.fetchone()['total']

# Abnormal ECG
    cursor.execute("""
     SELECT COUNT(*) AS total
     FROM predictions
     WHERE ecg_result='🫀 Abnormal ECG'
    """)

    abnormal_ecg = cursor.fetchone()['total']

    # Recent Predictions
    cursor.execute("""
        SELECT patient_name, age, prediction, ecg_result, confidence, created_at
        FROM predictions
        ORDER BY id DESC
        LIMIT 5
    """)
    recent_predictions = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template(
    "dashboard.html",
    total_patients=total_patients,
    total_predictions=total_predictions,
    high_risk=high_risk,
    low_risk=low_risk,
    normal_ecg=normal_ecg,
    abnormal_ecg=abnormal_ecg,
    recent_predictions=recent_predictions
)
# ---------------- ADD PATIENT ----------------
@app.route('/add_patient', methods=['GET', 'POST'])
def add_patient():

    if request.method == 'POST':

        patient_name = request.form['patient_name']
        age = request.form['age']
        gender = request.form['gender']
        blood_pressure = request.form['blood_pressure']
        cholesterol = request.form['cholesterol']
        heart_rate = request.form['heart_rate']
        diabetes = request.form['diabetes']
        smoking = request.form['smoking']
        exercise = request.form['exercise']
        family_history = request.form['family_history']

        conn = get_db_connection()
        cursor = conn.cursor()

        sql = """
        INSERT INTO patients
        (
            patient_name,
            age,
            gender,
            blood_pressure,
            cholesterol,
            heart_rate,
            diabetes,
            smoking,
            exercise,
            family_history
        )
        VALUES
        (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """

        values = (
            patient_name,
            age,
            gender,
            blood_pressure,
            cholesterol,
            heart_rate,
            diabetes,
            smoking,
            exercise,
            family_history
        )

        cursor.execute(sql, values)

        conn.commit()

        cursor.close()
        conn.close()

        return redirect('/dashboard')

    return render_template('add_patient.html')

# ---------------- VIEW PATIENT ----------------

@app.route('/view_patients')
def view_patients():

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT * FROM patients")

    patients = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template("view_patients.html", patients=patients)

# ------------PREDICT-------------

@app.route('/predict', methods=['GET', 'POST'])
@app.route('/predict/<int:id>', methods=['GET', 'POST'])
def predict(id=None):

    patient = None

    # Load patient details when clicking ❤️ Predict
    if id:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            "SELECT * FROM patients WHERE id=%s",
            (id,)
        )

        patient = cursor.fetchone()

        cursor.close()
        conn.close()

    if request.method == 'POST':

        patient_name = request.form['patient_name']

        features = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),
            float(request.form['thal'])
        ]

        scaled_data = scaler.transform([features])

        prediction = model.predict(scaled_data)

        probability = model.predict_proba(scaled_data)
        confidence = round(max(probability[0]) * 100, 2)

        if prediction[0] == 1:
            result = "HIGH RISK"
            color = "danger"

            recommendation = [
                "Consult a Cardiologist",
                "ECG Recommended",
                "Reduce Cholesterol",
                "Exercise Daily"
            ]
        else:
            result = "LOW RISK"
            color = "success"

            recommendation = [
                "Continue Healthy Lifestyle",
                "Exercise Regularly",
                "Annual Health Check-up"
            ]

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO predictions
            (patient_name, age, prediction, confidence)
            VALUES(%s,%s,%s,%s)
        """,
        (
            patient_name,
            int(features[0]),
            result,
            confidence
        ))

        conn.commit()

        cursor.close()
        conn.close()

        session['patient_name'] = patient_name
        session['age'] = int(features[0])
        session['result'] = result
        session['confidence'] = confidence
        session['recommendation'] = recommendation

        return render_template(
            "predict.html",
            patient=patient,
            result=result,
            confidence=confidence,
            recommendation=recommendation,
            color=color
        )

    return render_template(
        "predict.html",
        patient=patient
    )
# --------EDIT PATIENT-------

@app.route('/edit_patient/<int:id>', methods=['GET', 'POST'])
def edit_patient(id):

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    if request.method == 'POST':

        patient_name = request.form['patient_name']
        age = request.form['age']
        gender = request.form['gender']
        blood_pressure = request.form['blood_pressure']
        cholesterol = request.form['cholesterol']
        heart_rate = request.form['heart_rate']

        cursor.execute("""
            UPDATE patients
            SET
                patient_name=%s,
                age=%s,
                gender=%s,
                blood_pressure=%s,
                cholesterol=%s,
                heart_rate=%s
            WHERE id=%s
        """,
        (
            patient_name,
            age,
            gender,
            blood_pressure,
            cholesterol,
            heart_rate,
            id
        ))

        conn.commit()

        cursor.close()
        conn.close()

        return redirect('/view_patients')

    cursor.execute(
        "SELECT * FROM patients WHERE id=%s",
        (id,)
    )

    patient = cursor.fetchone()

    cursor.close()
    conn.close()

    return render_template(
        "edit_patient.html",
        patient=patient
    )
    
# --------DELETE PATIENT-------

@app.route('/delete_patient/<int:id>')
def delete_patient(id):

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM patients WHERE id=%s",
        (id,)
    )

    conn.commit()

    cursor.close()
    conn.close()

    return redirect('/view_patients')

# ---------PREDICTION HISTORY------

@app.route('/prediction_history')
def prediction_history():

    conn = get_db_connection()

    cursor = conn.cursor(dictionary=True)

    cursor.execute(
        "SELECT * FROM predictions ORDER BY id DESC"
    )

    predictions = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template(
        "prediction_history.html",
        predictions=predictions
    )


# --------- DOWNLOAD PDF REPORT ---------

@app.route('/download_report')
def download_report():

    from reportlab.pdfgen import canvas

    report_path = "reports/heart_report.pdf"

    c = canvas.Canvas(report_path)

    # Title
    c.setFont("Helvetica-Bold", 18)
    c.drawString(120, 800, "Heart Disease Prediction Report")

    # Patient Details
    c.setFont("Helvetica", 12)

    c.drawString(50,760,f"Patient Name : {session.get('patient_name', 'N/A')}")
    c.drawString(50,740,f"Age : {session.get('age', 'N/A')}")
    c.drawString(50,720,f"Heart Prediction : {session.get('result', 'N/A')}")
    c.drawString(50,700,f"Confidence : {session.get('confidence', 'N/A')} %")
    c.drawString(50,680,f"ECG Result : {session.get('ecg_result', 'N/A')}")
    c.drawString(50,650,f"Final Diagnosis : {session.get('final_result', 'N/A')}")

    # Recommendations
    c.drawString(50, 610, "Doctor Recommendation:")

    y = 590

    recommendations = session.get('recommendation', [])

    for item in recommendations:
        c.drawString(70, y, f"• {item}")
        y -= 20

    c.save()

    return send_file(
        report_path,
        as_attachment=True
    )

# ---------------- ECG PREDICTION ----------------

@app.route('/ecg_predict', methods=['GET', 'POST'])
def ecg_predict():

    result = None

    if request.method == 'POST':

        file = request.files['ecg_image']

        filename = file.filename

        upload_path = os.path.join(
            "static",
            "uploads",
            filename
        )

        file.save(upload_path)

        # Load Image
        img = image.load_img(
            upload_path,
            target_size=(224, 224)
        )

        img_array = image.img_to_array(img)

        img_array = img_array / 255.0

        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = ecg_model.predict(img_array)

        print("Prediction Value:", prediction)

        if prediction[0][0] > 0.5:
            result = "✅ Normal ECG"
        else:
            result = "🫀 Abnormal ECG Detected"
        

    return render_template(
        "ecg_predict.html",
        result=result
    )
# ------SMART PREDICTION--------

@app.route('/smart_predict', methods=['GET', 'POST'])
def smart_predict():

    result = None
    ecg_result = None
    confidence = None
    recommendation = None
    color = "success"

    final_result = None
    final_color = "success"

    if request.method == 'POST':

        patient_name = request.form['patient_name']

        features = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),
            float(request.form['thal'])
        ]

        # ---------------- HEART DISEASE MODEL ----------------

        scaled = scaler.transform([features])

        prediction = model.predict(scaled)

        probability = model.predict_proba(scaled)

        confidence = round(max(probability[0]) * 100, 2)

        if prediction[0] == 1:

            result = "❤️ HIGH RISK"
            color = "danger"

            recommendation = [
                "Consult Cardiologist",
                "ECG Recommended",
                "Reduce Cholesterol",
                "Exercise Daily"
            ]

        else:

            result = "💚 LOW RISK"
            color = "success"

            recommendation = [
                "Healthy Lifestyle",
                "Annual Check-up",
                "Exercise Regularly"
            ]

        # ---------------- ECG MODEL ----------------

        file = request.files['ecg_image']

        filename = file.filename

        upload_folder = os.path.join(app.root_path, "static", "uploads")

        os.makedirs(upload_folder, exist_ok=True)

        upload_path = os.path.join(upload_folder, filename)

        file.save(upload_path)

        img = image.load_img(
            upload_path,
            target_size=(224, 224)
        )

        img_array = image.img_to_array(img)

        img_array = img_array / 255.0

        img_array = np.expand_dims(img_array, axis=0)

        ecg_prediction = ecg_model.predict(img_array)

        if ecg_prediction[0][0] > 0.5:
            ecg_result = "✅ Normal ECG"
        else:
            ecg_result = "🫀 Abnormal ECG"

        # ---------------- FINAL AI DIAGNOSIS ----------------

        if result == "❤️ HIGH RISK" and ecg_result == "🫀 Abnormal ECG":

            final_result = "🚨 VERY HIGH POSSIBILITY OF HEART DISEASE"
            final_color = "danger"

        elif result == "❤️ HIGH RISK":

            final_result = "⚠️ HIGH RISK - Further Medical Examination Required"
            final_color = "warning"

        elif ecg_result == "🫀 Abnormal ECG":

            final_result = "⚠️ ECG Abnormality Detected - Consult Cardiologist"
            final_color = "warning"

        else:

            final_result = "✅ HEART APPEARS HEALTHY"
            final_color = "success"

        # ---------------- SAVE TO DATABASE ----------------

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO predictions
        (patient_name, age, prediction, confidence, ecg_result, final_diagnosis)
        VALUES (%s,%s,%s,%s,%s,%s)
        """,
        (
            patient_name,
            int(features[0]),
            result,
            confidence,
            ecg_result,
            final_result
        ))

        conn.commit()

        cursor.close()
        conn.close()

        # ---------------- SAVE TO SESSION ----------------

        session['patient_name'] = patient_name
        session['age'] = int(features[0])
        session['result'] = result
        session['confidence'] = confidence
        session['recommendation'] = recommendation
        session['ecg_result'] = ecg_result
        session['final_result'] = final_result

        return render_template(
            "smart_predict.html",
            result=result,
            ecg_result=ecg_result,
            confidence=confidence,
            recommendation=recommendation,
            color=color,
            final_result=final_result,
            final_color=final_color
        )

    return render_template("smart_predict.html")
# ---------------- RUN APPLICATION ----------------
if __name__ == "__main__":
    app.run(debug=True)