
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide"
)

API_URL = "https://student-performance-api-unza.onrender.com/predict"
BASE_DIR = Path(__file__).resolve().parent

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background: #111c31;
}
h1, h2, h3, p, label {
    color: #f1f5f9 !important;
}
.metric-card {
    background: #17243a;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #293b57;
}
.metric-label {
    color: #94a3b8;
    font-size: 14px;
}
.metric-value {
    color: #38bdf8;
    font-size: 27px;
    font-weight: bold;
}
div.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 9px;
    height: 48px;
    width: 100%;
    font-weight: bold;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🎓 Student Performance Analytics")
st.caption("Machine Learning Based Student Grade Prediction")
st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🎓 Student Analytics")
st.sidebar.write("Student Performance Prediction System")

try:
    api_status = requests.get(
       "https://student-performance-api-unza.onrender.com/",
        timeout=3
    ).status_code == 200
except requests.exceptions.RequestException:
    api_status = False

if api_status:
    st.sidebar.success("API Connected")
else:
    st.sidebar.error("API Disconnected")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Predict Grade", "Dataset Insights", "Prediction History"]
)

# ---------------- LOAD DATASET ----------------
@st.cache_data
def load_dataset():
    path = BASE_DIR / "student" / "student-mat.csv"
    return pd.read_csv(path, sep=";")

try:
    df = load_dataset()
except Exception:
    df = pd.DataFrame()

# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.subheader("Project Overview")

    if not df.empty:
        total_students = len(df)
        average_grade = df["G3"].mean()
        pass_rate = (df["G3"] >= 10).mean() * 100
        avg_studytime = df["studytime"].mean()

        c1, c2, c3, c4 = st.columns(4)

        metrics = [
            (c1, "Total Students", f"{total_students:,}"),
            (c2, "Average Final Grade", f"{average_grade:.2f}/20"),
            (c3, "Pass Rate", f"{pass_rate:.1f}%"),
            (c4, "Average Study Time", f"{avg_studytime:.2f}/4")
        ]

        for col, label, value in metrics:
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{value}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        st.divider()
        left, right = st.columns(2)

        with left:
            st.subheader("Final Grade Distribution")
            fig = px.histogram(
                df,
                x="G3",
                nbins=20,
                color_discrete_sequence=["#38bdf8"]
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#17243a",
                xaxis_title="Final Grade",
                yaxis_title="Number of Students"
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.subheader("Study Time vs Final Grade")
            study_data = df.groupby("studytime")["G3"].mean().reset_index()
            fig = px.bar(
                study_data,
                x="studytime",
                y="G3",
                color="G3",
                color_continuous_scale="blues",
                labels={
                    "studytime": "Study Time Level",
                    "G3": "Average Final Grade"
                }
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#17243a"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.info("Dataset: Student Mathematics Performance (student-mat.csv)")

    else:
        st.warning("Dataset could not be loaded.")

# ---------------- PREDICT GRADE ----------------
elif page == "Predict Grade":

    st.subheader("Enter Student Information")
    st.write("Fill in the student's details to predict the final grade.")

    with st.form("student_form"):

        st.markdown("### Personal Information")
        c1, c2, c3 = st.columns(3)

        with c1:
            school = st.selectbox("School", ["GP", "MS"])
            sex = st.selectbox("Gender", ["F", "M"])
            age = st.number_input("Age", 15, 22, 18)
            address = st.selectbox("Address", ["U", "R"])
            famsize = st.selectbox("Family Size", ["GT3", "LE3"])
            Pstatus = st.selectbox("Parent Status", ["T", "A"])

        with c2:
            Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
            Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
            Mjob = st.selectbox(
                "Mother's Job",
                ["teacher", "health", "services", "at_home", "other"]
            )
            Fjob = st.selectbox(
                "Father's Job",
                ["teacher", "health", "services", "at_home", "other"]
            )
            reason = st.selectbox(
                "School Choice Reason",
                ["home", "reputation", "course", "other"]
            )
            guardian = st.selectbox("Guardian", ["mother", "father", "other"])

        with c3:
            traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
            studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
            failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])
            absences = st.number_input("Absences", 0, 100, 2)

        st.divider()
        st.markdown("### Family & Lifestyle")

        c4, c5, c6 = st.columns(3)

        with c4:
            schoolsup = st.selectbox("School Support", ["yes", "no"])
            famsup = st.selectbox("Family Support", ["yes", "no"])
            paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
            activities = st.selectbox("Extra Activities", ["yes", "no"])

        with c5:
            nursery = st.selectbox("Attended Nursery", ["yes", "no"])
            higher = st.selectbox("Wants Higher Education", ["yes", "no"])
            internet = st.selectbox("Internet Access", ["yes", "no"])
            romantic = st.selectbox("In a Relationship", ["yes", "no"])

        with c6:
            famrel = st.selectbox("Family Relationship Quality", [1, 2, 3, 4, 5])
            freetime = st.selectbox("Free Time", [1, 2, 3, 4, 5])
            goout = st.selectbox("Going Out", [1, 2, 3, 4, 5])
            health = st.selectbox("Health Status", [1, 2, 3, 4, 5])

        Dalc = st.selectbox("Workday Alcohol Consumption", [1, 2, 3, 4, 5])
        Walc = st.selectbox("Weekend Alcohol Consumption", [1, 2, 3, 4, 5])

        st.divider()
        st.markdown("### Previous Academic Grades")

        c7, c8 = st.columns(2)
        with c7:
            G1 = st.number_input("First Period Grade (G1)", 0, 20, 12)
        with c8:
            G2 = st.number_input("Second Period Grade (G2)", 0, 20, 13)

        submitted = st.form_submit_button("🎯 Predict Final Grade")

    if submitted:

        student_data = {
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
        }

        try:
            response = requests.post(
                API_URL,
                json=student_data,
                timeout=10
            )
            response.raise_for_status()

            grade = response.json()["predicted_final_grade"]

            st.session_state.history.append({
                "Prediction": len(st.session_state.history) + 1,
                "G1": G1,
                "G2": G2,
                "Study Time": studytime,
                "Predicted Grade": grade
            })

            st.divider()
            st.subheader("Prediction Result")

            result1, result2 = st.columns([1, 2])

            with result1:
                st.metric("Predicted Final Grade", f"{grade:.2f} / 20")

            with result2:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=grade,
                    number={"suffix": " / 20"},
                    gauge={
                        "axis": {"range": [0, 20]},
                        "bar": {"color": "#38bdf8"},
                        "steps": [
                            {"range": [0, 10], "color": "#7f1d1d"},
                            {"range": [10, 15], "color": "#854d0e"},
                            {"range": [15, 20], "color": "#166534"}
                        ]
                    }
                ))
                gauge.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0b1120",
                    height=260,
                    margin=dict(t=30, b=10, l=20, r=20)
                )
                st.plotly_chart(gauge, use_container_width=True)

            if grade >= 15:
                st.success("Excellent predicted performance!")
            elif grade >= 10:
                st.info("Average predicted performance.")
            else:
                st.warning("Student may need additional academic support.")

        except requests.exceptions.RequestException as e:
            st.error("Could not connect to prediction API.")
            st.caption(str(e))

# ---------------- DATASET INSIGHTS ----------------
elif page == "Dataset Insights":

    st.subheader("📊 Dataset Insights")

    if not df.empty:

        st.write("Explore the Mathematics student dataset.")

        col1, col2 = st.columns(2)

        with col1:
            fig = px.box(
                df,
                x="sex",
                y="G3",
                color="sex",
                title="Final Grade by Gender",
                template="plotly_dark"
            )
            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#17243a"
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.scatter(
                df,
                x="G1",
                y="G3",
                color="studytime",
                size="absences",
                title="Previous Grade vs Final Grade",
                template="plotly_dark",
                labels={"G1": "First Period Grade", "G3": "Final Grade"}
            )
            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#17243a"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

    else:
        st.warning("Dataset could not be loaded.")

# ---------------- PREDICTION HISTORY ----------------
elif page == "Prediction History":

    st.subheader("🕘 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(history_df, use_container_width=True)

        fig = px.line(
            history_df,
            x="Prediction",
            y="Predicted Grade",
            markers=True,
            title="Predicted Grade Trend",
            template="plotly_dark"
        )
        fig.update_layout(
            paper_bgcolor="#0b1120",
            plot_bgcolor="#17243a"
        )
        st.plotly_chart(fig, use_container_width=True)

        if st.button("Clear Prediction History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No predictions yet. Make a prediction to see your history.")

