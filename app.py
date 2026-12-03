
import os
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score, classification_report

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="College Admission Prediction",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.title("🎓 College Admission Prediction System")
st.write("Machine Learning Based College Admission Analysis")
st.divider()

# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------
@st.cache_data
def load_regression_data():
    df = pd.read_csv(os.path.join(BASE_DIR, "admission_data.csv"))
    df.columns = df.columns.str.strip()
    return df

@st.cache_data
def load_classification_data():
    path = os.path.join(
        BASE_DIR, "genz_college_admission_prediction.csv"
    )
    # Limit rows to reduce RAM usage
    df = pd.read_csv(path, nrows=100000)
    df.columns = df.columns.str.strip()
    return df

# --------------------------------------------------
# TRAIN REGRESSION MODEL
# --------------------------------------------------
@st.cache_resource
def train_regression_model():
    df = load_regression_data()

    X = df.drop(columns=["Chance of Admit"])
    y = df["Chance of Admit"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LinearRegression()
    model.fit(X_scaled, y)

    return model, scaler, X.columns.tolist(), r2_score(
        y, model.predict(X_scaled)
    )

# --------------------------------------------------
# TRAIN CLASSIFICATION MODEL
# --------------------------------------------------
@st.cache_resource
def train_classification_model():
    df = load_classification_data()

    df = df.drop(columns=["student_id"], errors="ignore")
    df = df.dropna(subset=["admission_status"])

    y = df["admission_status"].astype(int)
    X = df.drop(columns=["admission_status"])

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    preprocessing = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_cols
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_cols
        )
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(max_iter=500))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, X, numeric_cols, categorical_cols

# --------------------------------------------------
# TABS
# --------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Admission Chance",
    "🎯 Admission Status",
    "📈 Project Analysis"
])

# ==================================================
# TAB 1 - REGRESSION
# ==================================================
with tab1:
    st.header("Admission Chance Prediction")
    st.write("Enter the student's academic details.")

    try:
        reg_model, scaler, features, reg_score = train_regression_model()

        st.metric("Regression R² Score", f"{reg_score * 100:.2f}%")

        with st.form("regression_form"):
            col1, col2 = st.columns(2)

            with col1:
                gre = st.number_input("GRE Score", 260, 340, 320)
                toefl = st.number_input("TOEFL Score", 0, 120, 110)
                rating = st.slider("University Rating", 1, 5, 4)
                sop = st.slider("SOP Rating", 1.0, 5.0, 4.0, 0.5)

            with col2:
                lor = st.slider("LOR Rating", 1.0, 5.0, 4.0, 0.5)
                cgpa = st.number_input("CGPA", 0.0, 10.0, 9.0)
                research = st.selectbox("Research Experience", [0, 1])

            submit1 = st.form_submit_button(
                "Predict Admission Chance",
                use_container_width=True
            )

        if submit1:
            student = pd.DataFrame([{
                "GRE Score": gre,
                "TOEFL Score": toefl,
                "University Rating": rating,
                "SOP": sop,
                "LOR": lor,
                "CGPA": cgpa,
                "Research": research
            }])

            student = student[features]
            prediction = float(
                reg_model.predict(scaler.transform(student))[0]
            )
            prediction = float(np.clip(prediction, 0, 1))

            st.success(
                f"Predicted Admission Chance: {prediction * 100:.2f}%"
            )
            st.progress(prediction)

    except Exception as e:
        st.error(f"Regression error: {e}")

# ==================================================
# TAB 2 - CLASSIFICATION
# ==================================================
with tab2:
    st.header("Admission Status Prediction")
    st.write("Enter the student's profile details.")

    try:
        clf_model, clf_accuracy, clf_data, num_cols, cat_cols = (
            train_classification_model()
        )

        st.metric(
            "Classification Accuracy (100,000-row sample)",
            f"{clf_accuracy * 100:.2f}%"
        )

        with st.form("classification_form"):
            st.subheader("Student Information")

            c1, c2, c3 = st.columns(3)

            with c1:
                age = st.number_input("Age", 15, 40, 19)
                gender = st.selectbox(
                    "Gender", sorted(clf_data["gender"].dropna().unique())
                )
                state = st.selectbox(
                    "State", sorted(clf_data["state"].dropna().unique())
                )
                income = st.number_input(
                    "Family Income", 0, 1000000, 40000
                )
                gpa = st.number_input(
                    "High School GPA", 0.0, 5.0, 3.5
                )

            with c2:
                sat = st.number_input("SAT Score", 400, 1600, 1100)
                act = st.number_input("ACT Score", 1, 36, 25)
                attendance = st.slider(
                    "Attendance Rate", 0.0, 100.0, 90.0
                )
                ap = st.number_input("AP Courses", 0, 30, 3)
                extracurricular = st.number_input(
                    "Extracurricular Activities", 0, 30, 3
                )

            with c3:
                volunteer = st.number_input("Volunteer Hours", 0, 1000, 50)
                leadership = st.number_input(
                    "Leadership Positions", 0, 20, 1
                )
                coding = st.number_input("Coding Projects", 0, 50, 2)
                social = st.number_input(
                    "Social Media Hours", 0.0, 24.0, 4.0
                )
                certifications = st.number_input(
                    "Online Certifications", 0, 50, 2
                )

            st.subheader("Application Scores")

            c4, c5, c6 = st.columns(3)

            with c4:
                essay = st.slider("Essay Score", 0.0, 100.0, 75.0)
            with c5:
                recommendation = st.slider(
                    "Recommendation Score", 0.0, 100.0, 75.0
                )
            with c6:
                interview = st.slider(
                    "Interview Score", 0.0, 100.0, 75.0
                )

            submit2 = st.form_submit_button(
                "Predict Admission Status",
                use_container_width=True
            )

        if submit2:
            student = pd.DataFrame([{
                "age": age,
                "gender": gender,
                "state": state,
                "family_income": income,
                "high_school_gpa": gpa,
                "sat_score": sat,
                "act_score": act,
                "attendance_rate": attendance,
                "ap_courses": ap,
                "extracurricular_count": extracurricular,
                "volunteer_hours": volunteer,
                "leadership_positions": leadership,
                "coding_projects": coding,
                "social_media_hours": social,
                "online_certifications": certifications,
                "essay_score": essay,
                "recommendation_score": recommendation,
                "interview_score": interview
            }])

            student = student[clf_data.columns]

            result = int(clf_model.predict(student)[0])
            probabilities = clf_model.predict_proba(student)[0]
            confidence = float(max(probabilities))

            if result == 1:
                st.success("Predicted Status: ADMITTED")
            else:
                st.warning("Predicted Status: NOT ADMITTED")

            st.metric("Model Confidence", f"{confidence * 100:.2f}%")

    except Exception as e:
        st.error(f"Classification error: {e}")

# ==================================================
# TAB 3 - PROJECT ANALYSIS
# ==================================================
with tab3:
    st.header("Project Analysis and Visualizations")

    st.subheader("Regression Results")

    regression_images = [
        ("d1_actual_vs_predicted.png", "Actual vs Predicted"),
        ("d1_correlation_heatmap.png", "Correlation Heatmap"),
        ("d1_feature_importance.png", "Feature Importance")
    ]

    for filename, caption in regression_images:
        filepath = os.path.join(BASE_DIR, filename)
        if os.path.exists(filepath):
            st.image(filepath, caption=caption, use_container_width=True)

    st.divider()
    st.subheader("Classification Results")

    classification_images = [
        ("d2_correlation_heatmap.png", "Correlation Heatmap"),
        ("d2_confusion_matrix.png", "Confusion Matrix"),
        ("d2_feature_importance.png", "Feature Importance")
    ]

    for filename, caption in classification_images:
        filepath = os.path.join(BASE_DIR, filename)
        if os.path.exists(filepath):
            st.image(filepath, caption=caption, use_container_width=True)

st.divider()
st.caption("College Admission Prediction | Machine Learning Project")
