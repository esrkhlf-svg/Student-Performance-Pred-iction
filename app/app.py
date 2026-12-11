import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="Student Performance predictihon",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ==============================
# CUSTOM BLACK & BROWN THEME
# ==============================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #100D0B, #211812, #302219);
    color: #F5EBDD;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #17110D;
    border-right: 1px solid #60442F;
}

/* Main Titles */
h1 {
    color: #E8C9A5 !important;
    font-size: 38px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #C49A72 !important;
    font-weight: 700 !important;
}

/* Text */
p, label {
    color: #E8DFD3 !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #795238, #A47750);
    color: white !important;
    border: 1px solid #B58A63;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #B58A63;
    transform: scale(1.02);
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: #241A14;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #795238;
}

/* Forms */
[data-testid="stForm"] {
    background: #211812;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #60442F;
}

/* Input Fields */
.stTextInput input,
.stNumberInput input {
    background-color: #302219 !important;
    color: white !important;
    border-radius: 8px;
}

/* Select Boxes */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #302219;
    color: white;
    border-radius: 8px;
}

/* Dividers */
hr {
    border-color: #60442F;
}

/* Success Messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* General Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 15px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-thumb {
    background: #A47750;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==============================
# PROJECT PATHS
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
# Load Student Dataset

DATA_PATH = BASE_DIR / "dataset" / "student-mat.csv"

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH, sep=";")

df_dashboard = load_dataset()
# Load trained models
@st.cache_resource
def load_models():
    regression_model = joblib.load(MODELS_DIR / "regression_model.pkl")
    classification_model = joblib.load(MODELS_DIR / "classification_model.pkl")
    clustering_model = joblib.load(MODELS_DIR / "clustering_model.pkl")
    clustering_preprocessor = joblib.load(MODELS_DIR / "clustering_preprocessor.pkl")

    return (
        regression_model,
        classification_model,
        clustering_model,
        clustering_preprocessor
    )

regression_model, classification_model, clustering_model, clustering_preprocessor = load_models()

# Application title
st.title("🎓 Student Performance Prediction System")
st.write("An intelligent system for predicting and analyzing student performance.")

st.divider()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a section:",
    ["Home", "Student Prediction", "About Project"]
)

# Student input form
def get_student_data():

    with st.form("student_form"):

        st.subheader("👤 Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            school = st.selectbox(
                "School",
                ["GP", "MS"],
                format_func=lambda x: {
                    "GP": "School GP",
                    "MS": "School MS"
                }[x]
            )

            sex = st.selectbox(
                "Gender",
                ["F", "M"],
                format_func=lambda x: {
                    "F": "Female",
                    "M": "Male"
                }[x]
            )

            age = st.slider("Student's Age", 15, 22, 17)

            address = st.selectbox(
                "Where does the student live?",
                ["U", "R"],
                format_func=lambda x: {
                    "U": "Urban area (City)",
                    "R": "Rural area (Countryside)"
                }[x]
            )

        with col2:
            famsize = st.selectbox(
                "Number of family members",
                ["LE3", "GT3"],
                format_func=lambda x: {
                    "LE3": "3 or fewer people",
                    "GT3": "More than 3 people"
                }[x]
            )

            Pstatus = st.selectbox(
                "Parents' living status",
                ["T", "A"],
                format_func=lambda x: {
                    "T": "Living together",
                    "A": "Living apart"
                }[x]
            )

        st.divider()

        st.subheader("👨‍👩‍👧 Family Information")

        col1, col2 = st.columns(2)

        with col1:
            Medu = st.slider(
                "Mother's Education Level",
                0, 4, 2,
                help="0: No education, 4: Higher education"
            )

            Mjob = st.selectbox(
                "Mother's Occupation",
                ["teacher", "health", "services", "at_home", "other"],
                format_func=lambda x: {
                    "teacher": "Teacher",
                    "health": "Healthcare",
                    "services": "Services",
                    "at_home": "At home",
                    "other": "Other"
                }[x]
            )

        with col2:
            Fedu = st.slider(
                "Father's Education Level",
                0, 4, 2,
                help="0: No education, 4: Higher education"
            )

            Fjob = st.selectbox(
                "Father's Occupation",
                ["teacher", "health", "services", "at_home", "other"],
                format_func=lambda x: {
                    "teacher": "Teacher",
                    "health": "Healthcare",
                    "services": "Services",
                    "at_home": "At home",
                    "other": "Other"
                }[x]
            )

        guardian = st.selectbox(
            "Who is the student's main guardian?",
            ["mother", "father", "other"],
            format_func=lambda x: {
                "mother": "Mother",
                "father": "Father",
                "other": "Other"
            }[x]
        )

        reason = st.selectbox(
            "Main reason for choosing this school",
            ["home", "reputation", "course", "other"],
            format_func=lambda x: {
                "home": "Close to home",
                "reputation": "School reputation",
                "course": "Available courses",
                "other": "Other reasons"
            }[x]
        )

        st.divider()

        st.subheader("📚 Study Habits")

        col1, col2 = st.columns(2)

        with col1:
            studytime = st.slider(
                "Weekly Study Time",
                1, 4, 2,
                help="1: Less than 2 hours, 2: 2–5 hours, 3: 5–10 hours, 4: More than 10 hours"
            )

            traveltime = st.slider(
                "Travel Time to School",
                1, 4, 1,
                help="1: Less than 15 min, 2: 15–30 min, 3: 30–60 min, 4: More than 60 min"
            )

            failures = st.slider(
                "Number of Previous Class Failures",
                0, 3, 0
            )

            schoolsup = st.selectbox(
                "Does the student receive extra school support?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

            famsup = st.selectbox(
                "Does the student receive family study support?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

        with col2:
            paid = st.selectbox(
                "Does the student attend extra paid classes?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

            higher = st.selectbox(
                "Does the student want to pursue higher education?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

            internet = st.selectbox(
                "Does the student have internet access?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

        st.divider()

        st.subheader("🎯 Academic Performance")

        col1, col2 = st.columns(2)

        with col1:
            G1 = st.slider(
                "First Period Grade",
                0, 20, 10
            )

        with col2:
            G2 = st.slider(
                "Second Period Grade",
                0, 20, 10
            )

        absences = st.number_input(
            "Number of School Absences",
            min_value=0,
            max_value=100,
            value=0
        )

        st.divider()

        st.subheader("🌿 Lifestyle & Activities")

        col1, col2 = st.columns(2)

        with col1:
            activities = st.selectbox(
                "Does the student participate in extracurricular activities?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

            nursery = st.selectbox(
                "Did the student attend nursery school?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

            romantic = st.selectbox(
                "Is the student in a romantic relationship?",
                ["yes", "no"],
                format_func=lambda x: "Yes" if x == "yes" else "No"
            )

            famrel = st.slider(
                "Family Relationship Quality",
                1, 5, 4,
                help="1: Very bad, 5: Excellent"
            )

            health = st.slider(
                "General Health Rating",
                1, 5, 3,
                help="1: Very poor, 5: Very good"
            )

        with col2:
            freetime = st.slider(
                "Free Time Rating",
                1, 5, 3,
                help="1: Very low, 5: Very high"
            )

            goout = st.slider(
                "Going Out Frequency",
                1, 5, 3,
                help="1: Very low, 5: Very high"
            )

            Dalc = st.slider(
                "Weekday Alcohol Consumption Rating",
                1, 5, 1,
                help="Dataset rating: 1 is very low and 5 is very high."
            )

            Walc = st.slider(
                "Weekend Alcohol Consumption Rating",
                1, 5, 1,
                help="Dataset rating: 1 is very low and 5 is very high."
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Student Performance"
        )

    if submitted:

        student = pd.DataFrame([{
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences,
            "G1": G1,
            "G2": G2
        }])

        return student

    return None
               


# Home page
# ==============================
# HOME DASHBOARD
# ==============================
if page == "Home":

    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #17110D, #60442F);
            padding: 40px;
            border-radius: 20px;
            margin-bottom: 25px;
            border: 1px solid #A47750;
        ">
            <h1 style="color:#F5EBDD !important;">
                🎓 Student Performance Analysis
            </h1>
            <p style="color:#E8C9A5 !important; font-size:18px;">
                Discover academic patterns, predict student grades,
                and understand performance through Machine Learning.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.subheader("Welcome to Our AI System")

    st.write("""
    This application uses Machine Learning techniques to analyze
    student information and academic records.

    It provides predictions and insights to help understand
    different aspects of student performance.
    """)

    st.divider()

    st.subheader("Machine Learning Techniques")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="background:#241A14;padding:22px;
        border-radius:15px;border:1px solid #795238;text-align:center;">
            <h2>📊</h2>
            <h3>Regression</h3>
            <p>Predict the student's final academic grade.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:#241A14;padding:22px;
        border-radius:15px;border:1px solid #795238;text-align:center;">
            <h2>🎯</h2>
            <h3>Classification</h3>
            <p>Classify students into Low, Medium, and High performance levels.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background:#241A14;padding:22px;
        border-radius:15px;border:1px solid #795238;text-align:center;">
            <h2>👥</h2>
            <h3>Clustering</h3>
            <p>Group students according to similar characteristics.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyze student academic and personal information.
    - Estimate final grades using Regression models.
    - Identify student performance categories using Classification.
    - Discover similarities between students using Clustering.
    - Present Machine Learning results through an interactive interface.
    """)

    st.divider()

    st.subheader("How It Works")

    st.markdown("""
    **01 — Enter Data**

    Provide the student's academic and personal information.

    **02 — Analyze**

    Our trained Machine Learning models process the entered data.

    **03 — Get Predictions**

    View the predicted grade, performance level, and student group.
    """)

    st.info(
        "Go to Student Prediction from the sidebar to start analyzing student performance."
    )


# Prediction page
elif page == "Student Prediction":

    st.header("Student Performance Prediction")

    student_data = get_student_data()

    if student_data is not None:

        st.divider()

        # Regression
        predicted_grade = regression_model.predict(student_data)[0]

        # Classification
        predicted_class = classification_model.predict(student_data)[0]

        # Clustering
        processed_data = clustering_preprocessor.transform(student_data)
        predicted_cluster = clustering_model.predict(processed_data)[0]

        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Predicted Final Grade", f"{predicted_grade:.2f} / 20")
        col2.metric("Performance Level", str(predicted_class))
        col3.metric("Student Group", f"Cluster {predicted_cluster}")

        st.success("Predictions completed successfully!")

        st.caption(
            "These results are machine-learning predictions based on the "
            "training dataset. They are estimates, not guaranteed outcomes."
        )


# About page
elif page == "About Project":

    st.header("About the Project")

    st.write("""
    Student Performance Prediction is a Machine Learning project
    that analyzes student information and academic records.

    **Machine Learning Techniques:**

    - Linear Regression / Random Forest Regression
    - Logistic Regression / Random Forest Classification
    - K-Means Clustering

    **Main Objectives:**

    1. Predict students' final grades.
    2. Classify students into performance levels.
    3. Group students based on similar characteristics.
    """)

    st.info(
        "The clustering groups are exploratory. "
        "The silhouette score indicates that the groups are not strongly separated."
    )