import streamlit as st
import pandas as pd
import plotly.express as px
import re
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="SkillSync AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# HIGH-CONTRAST LAVENDER / PURPLE THEME
# The main-content rule deliberately targets Streamlit's
# actual stMain container and forces readable text colours.
# Sidebar and buttons are styled separately afterwards.
# =========================================================
st.markdown("""
<style>
/* App backgrounds */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #F7F5FC !important;
}

/* Main content: force dark text, including Streamlit markdown */
[data-testid="stMain"] {
    color: #26183F !important;
}
[data-testid="stMain"] * {
    color: #26183F !important;
    opacity: 1 !important;
}

/* Main headings */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #45266F !important;
    -webkit-text-fill-color: #45266F !important;
    font-weight: 800 !important;
}

/* Keep muted text readable too */
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] * {
    color: #514365 !important;
    -webkit-text-fill-color: #514365 !important;
}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background-color: #281B43 !important;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D3C2EA !important;
    border-radius: 14px !important;
}

/* Inputs */
[data-testid="stMain"] input,
[data-testid="stMain"] textarea {
    background-color: #FFFFFF !important;
    color: #26183F !important;
    -webkit-text-fill-color: #26183F !important;
    opacity: 1 !important;
}
[data-testid="stMain"] input::placeholder,
[data-testid="stMain"] textarea::placeholder {
    color: #66577C !important;
    -webkit-text-fill-color: #66577C !important;
    opacity: 1 !important;
}

/* Select boxes and dropdown menus */
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
}
[data-baseweb="select"] *,
[data-baseweb="menu"] * {
    color: #26183F !important;
    -webkit-text-fill-color: #26183F !important;
}

/* Buttons: override the main-content dark-text rule */
[data-testid="stMain"] .stButton button,
[data-testid="stMain"] .stDownloadButton button {
    background-color: #6545A5 !important;
    border: 1px solid #6545A5 !important;
    border-radius: 10px !important;
}
[data-testid="stMain"] .stButton button *,
[data-testid="stMain"] .stDownloadButton button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #EAE2F8 !important;
    padding: 14px !important;
    border-radius: 12px !important;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #26183F !important;
    -webkit-text-fill-color: #26183F !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px !important;
}
[data-testid="stAlert"] * {
    color: #26183F !important;
    -webkit-text-fill-color: #26183F !important;
}

/* Progress and separators */
.stProgress > div > div {
    background-color: #6545A5 !important;
}
hr {
    border-color: #D8C8EF !important;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# CAREER INFORMATION
# =========================================================
CAREERS = {
    "Data Scientist": {
        "skills": ["python", "statistics", "machine learning", "pandas", "sql", "data analysis"],
        "description": "Analyze data and build predictive models to solve real-world problems.",
        "roadmap": ["Learn Python programming", "Study statistics and probability", "Practice Pandas and NumPy", "Learn SQL and data visualization", "Study machine learning", "Build data science projects"],
        "courses": ["Python for Data Science", "Statistics Fundamentals", "Machine Learning Basics", "SQL for Data Analysis"]
    },
    "AI Engineer": {
        "skills": ["python", "machine learning", "deep learning", "neural networks", "tensorflow", "mathematics"],
        "description": "Develop intelligent applications using artificial intelligence.",
        "roadmap": ["Learn Python", "Study linear algebra and probability", "Understand machine learning", "Learn neural networks", "Explore deep learning frameworks", "Build AI applications"],
        "courses": ["Introduction to AI", "Machine Learning", "Deep Learning Fundamentals", "TensorFlow Basics"]
    },
    "Web Developer": {
        "skills": ["html", "css", "javascript", "react", "node.js", "web development"],
        "description": "Create interactive websites and web applications.",
        "roadmap": ["Learn HTML", "Learn CSS", "Practice JavaScript", "Understand responsive design", "Learn React", "Build full-stack projects"],
        "courses": ["HTML and CSS", "JavaScript Essentials", "React Development", "Node.js Fundamentals"]
    },
    "Python Developer": {
        "skills": ["python", "oop", "data structures", "algorithms", "sql", "git"],
        "description": "Develop software applications using Python.",
        "roadmap": ["Learn Python fundamentals", "Understand object-oriented programming", "Practice data structures", "Study algorithms", "Learn databases", "Build Python projects"],
        "courses": ["Python Programming", "Object-Oriented Programming", "Data Structures", "Database Fundamentals"]
    },
    "Cybersecurity Analyst": {
        "skills": ["networking", "linux", "cybersecurity", "python", "security", "ethical hacking"],
        "description": "Help protect computer systems, networks, and information.",
        "roadmap": ["Learn computer networking", "Understand Linux", "Study security fundamentals", "Learn common security concepts", "Practice in authorized learning labs", "Build security projects"],
        "courses": ["Networking Fundamentals", "Linux Basics", "Cybersecurity Essentials", "Security Fundamentals"]
    },
    "Cloud Engineer": {
        "skills": ["cloud computing", "aws", "linux", "networking", "python", "docker"],
        "description": "Design and manage applications and infrastructure on cloud platforms.",
        "roadmap": ["Learn networking basics", "Understand Linux", "Study cloud computing", "Explore AWS fundamentals", "Learn Docker basics", "Deploy a cloud project"],
        "courses": ["Cloud Computing Basics", "AWS Cloud Practitioner", "Linux Essentials", "Docker Fundamentals"]
    },
    "Database Administrator": {
        "skills": ["sql", "database", "mysql", "postgresql", "backup", "data management"],
        "description": "Manage databases and maintain organized, reliable data systems.",
        "roadmap": ["Learn database concepts", "Practice SQL", "Study relational databases", "Explore MySQL or PostgreSQL", "Understand database backup concepts", "Create a database project"],
        "courses": ["SQL Fundamentals", "Database Management", "MySQL Basics", "PostgreSQL Essentials"]
    },
    "UI/UX Designer": {
        "skills": ["ui design", "ux design", "figma", "wireframing", "prototyping", "design"],
        "description": "Design useful and easy-to-use digital experiences.",
        "roadmap": ["Learn design fundamentals", "Study user experience", "Practice wireframing", "Learn Figma", "Create interactive prototypes", "Build a design portfolio"],
        "courses": ["UI Design Fundamentals", "UX Design Basics", "Figma for Beginners", "Prototyping Essentials"]
    },
    "Software Developer": {
        "skills": ["programming", "java", "python", "oop", "data structures", "algorithms"],
        "description": "Build and maintain software applications.",
        "roadmap": ["Learn a programming language", "Study object-oriented programming", "Practice data structures", "Learn algorithms", "Understand software development", "Build software projects"],
        "courses": ["Programming Fundamentals", "Object-Oriented Programming", "Data Structures and Algorithms", "Software Engineering"]
    },
    "Business Analyst": {
        "skills": ["excel", "sql", "power bi", "data analysis", "communication", "statistics"],
        "description": "Use business data to support better decisions.",
        "roadmap": ["Learn Excel", "Understand business fundamentals", "Practice SQL", "Learn Power BI", "Study data analysis", "Create a business dashboard"],
        "courses": ["Advanced Excel", "SQL for Beginners", "Power BI Fundamentals", "Business Analytics"]
    },
    "Mobile App Developer": {
        "skills": ["java", "kotlin", "flutter", "dart", "programming", "ui design"],
        "description": "Create applications for mobile devices.",
        "roadmap": ["Learn programming fundamentals", "Study mobile development concepts", "Learn Flutter or Kotlin", "Understand mobile UI design", "Practice API integration", "Build a mobile application"],
        "courses": ["Mobile App Development", "Flutter Fundamentals", "Dart Programming", "Mobile UI Design"]
    },
    "DevOps Engineer": {
        "skills": ["linux", "git", "docker", "cloud computing", "python", "automation"],
        "description": "Improve software delivery through automation and infrastructure practices.",
        "roadmap": ["Learn Linux", "Understand Git", "Study networking basics", "Learn Docker", "Explore cloud fundamentals", "Practice automation"],
        "courses": ["Linux Essentials", "Git and GitHub", "Docker Basics", "Cloud Fundamentals"]
    }
}

# =========================================================
# TRAIN DEMONSTRATION KNN MODEL
# =========================================================
@st.cache_resource
def train_model():
    training_text = []
    training_labels = []

    for career, details in CAREERS.items():
        skills = details["skills"]
        training_text.append(" ".join(skills))
        training_labels.append(career)

        for i in range(len(skills)):
            sample = skills[:i] + skills[i + 1:]
            if sample:
                training_text.append(" ".join(sample))
                training_labels.append(career)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english"
    )
    X = vectorizer.fit_transform(training_text)

    model = KNeighborsClassifier(
        n_neighbors=3,
        metric="cosine",
        algorithm="brute"
    )
    model.fit(X, training_labels)
    return vectorizer, model

vectorizer, model = train_model()

# =========================================================
# SESSION STATE
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def clean_skills(text):
    return sorted(set(
        item.strip().lower()
        for item in re.split(r"[,;\n]", text)
        if item.strip()
    ))

def predict_career(user_skills):
    user_text = " ".join(user_skills)
    transformed = vectorizer.transform([user_text])
    return model.predict(transformed)[0]

def analyze_skills(user_skills, career):
    required = CAREERS[career]["skills"]

    # Exact skill matching avoids accidental partial matches.
    matched = [skill for skill in required if skill in user_skills]
    missing = [skill for skill in required if skill not in matched]
    percentage = round(len(matched) / len(required) * 100)
    return matched, missing, percentage

def save_prediction(skills, career):
    st.session_state.history.append({
        "Date": datetime.now().strftime("%d-%m-%Y %H:%M"),
        "Skills": ", ".join(skills),
        "Predicted Career": career
    })

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
st.sidebar.title("🎓 SkillSync AI")
st.sidebar.write("Intelligent Career Guidance System")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Career Prediction",
        "Skill Gap Analysis",
        "Learning Roadmap",
        "Course Recommendations",
        "History",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("AI-powered career guidance")

# =========================================================
# DASHBOARD
# =========================================================
if page == "Dashboard":
    st.title("🎓 SkillSync AI Dashboard")
    st.write(
        "Discover career opportunities, identify skill gaps, "
        "and create a personalized learning journey."
    )
    st.divider()

    c1, c2, c3 = st.columns(3)
    c1.metric("Career Domains", len(CAREERS))
    c2.metric("ML Algorithm", "KNN")
    c3.metric("Platform", "AI Powered")

    st.subheader("✨ Welcome to SkillSync AI")

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("🧠 Career Prediction")
            st.write("Predict a suitable career based on your current skills using a machine learning model.")
    with col2:
        with st.container(border=True):
            st.subheader("📊 Skill Gap Analysis")
            st.write("Compare your existing skills with career requirements and identify skills to develop.")

    col3, col4 = st.columns(2)
    with col3:
        with st.container(border=True):
            st.subheader("🗺️ Learning Roadmap")
            st.write("Get a structured step-by-step roadmap for your selected career.")
    with col4:
        with st.container(border=True):
            st.subheader("📚 Course Recommendations")
            st.write("Explore recommended learning topics for your chosen career.")

    st.subheader("🚀 Available Career Domains")
    career_columns = st.columns(3)
    for i, career in enumerate(CAREERS):
        with career_columns[i % 3]:
            with st.container(border=True):
                st.write("💼 " + career)

# =========================================================
# CAREER PREDICTION
# =========================================================
elif page == "Career Prediction":
    st.title("🧠 Career Prediction")
    st.write("Enter the technical skills you already know.")

    user_input = st.text_area(
        "Enter your skills",
        placeholder="Example: Python, SQL, Machine Learning, Statistics",
        height=130
    )

    if st.button("Predict My Career", use_container_width=True):
        user_skills = clean_skills(user_input)

        if not user_skills:
            st.warning("Please enter at least one skill.")
        else:
            prediction = predict_career(user_skills)
            st.session_state.last_result = {
                "career": prediction,
                "skills": user_skills,
                "date": datetime.now().strftime("%d-%m-%Y %H:%M")
            }
            save_prediction(user_skills, prediction)

            st.success("Career prediction completed!")
            with st.container(border=True):
                st.subheader("🎯 Predicted Career")
                st.header(prediction)
                st.write(CAREERS[prediction]["description"])

            st.info(
                "This is a demonstration ML model trained on a small, "
                "hand-created set of career skill examples. Treat the "
                "prediction as a learning suggestion, not a validated assessment."
            )

# =========================================================
# SKILL GAP ANALYSIS
# =========================================================
elif page == "Skill Gap Analysis":
    st.title("📊 Skill Gap Analysis")
    st.write("Compare your current skills with the requirements of a target career.")

    career = st.selectbox("Select your target career", list(CAREERS.keys()))
    skills_input = st.text_area(
        "Enter your current skills",
        placeholder="Example: Python, SQL, HTML, CSS",
        height=120
    )

    if st.button("Analyze Skill Gap", use_container_width=True):
        user_skills = clean_skills(skills_input)

        if not user_skills:
            st.warning("Please enter your current skills.")
        else:
            matched, missing, percentage = analyze_skills(user_skills, career)

            st.subheader("Your Skill Analysis")
            st.metric("Skill Match", f"{percentage}%")
            st.progress(percentage / 100)

            col1, col2 = st.columns(2)
            with col1:
                with st.container(border=True):
                    st.subheader("✅ Skills You Have")
                    if matched:
                        for skill in matched:
                            st.write("🟢 " + skill.title())
                    else:
                        st.write("No matching skills found.")

            with col2:
                with st.container(border=True):
                    st.subheader("📌 Skills to Learn")
                    if missing:
                        for skill in missing:
                            st.write("🔵 " + skill.title())
                    else:
                        st.write("You have all listed skills!")

            chart_data = pd.DataFrame({
                "Category": ["Matched Skills", "Missing Skills"],
                "Count": [len(matched), len(missing)]
            })

            fig = px.pie(
                chart_data,
                names="Category",
                values="Count",
                hole=0.55,
                color_discrete_sequence=["#6545A5", "#D8C8EF"]
            )
            fig.update_layout(
                paper_bgcolor="#F7F5FC",
                plot_bgcolor="#F7F5FC",
                font=dict(color="#26183F")
            )
            st.subheader("Skill Gap Visualization")
            st.plotly_chart(fig, use_container_width=True)

# =========================================================
# LEARNING ROADMAP
# =========================================================
elif page == "Learning Roadmap":
    st.title("🗺️ Personalized Learning Roadmap")
    st.write("Follow these steps to develop the skills required for your chosen career.")

    career = st.selectbox("Choose your career", list(CAREERS.keys()))
    st.subheader("Roadmap for " + career)

    for i, step in enumerate(CAREERS[career]["roadmap"], 1):
        with st.container(border=True):
            st.write(f"STEP {i}")
            st.write(step)

# =========================================================
# COURSE RECOMMENDATIONS
# =========================================================
elif page == "Course Recommendations":
    st.title("📚 Course Recommendations")
    st.write("Explore learning topics that can help you develop career skills.")

    career = st.selectbox("Select your career", list(CAREERS.keys()))
    st.subheader("Recommended Learning Topics")

    for i, course in enumerate(CAREERS[career]["courses"], 1):
        with st.container(border=True):
            st.write(f"{i}. {course}")
            st.write("Recommended for " + career)

# =========================================================
# HISTORY
# =========================================================
elif page == "History":
    st.title("📜 Prediction History")
    st.write("Your career predictions during this Streamlit session.")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        csv_data = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download History CSV",
            data=csv_data,
            file_name="skillsync_history.csv",
            mime="text/csv"
        )
    else:
        st.info("No predictions have been made in this session yet.")

# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "About Project":
    st.title("ℹ️ About SkillSync AI")
    st.write(
        "SkillSync AI is an educational career guidance prototype "
        "that uses machine learning to suggest career paths based "
        "on a user's technical skills."
    )

    st.subheader("🎯 Project Objectives")
    objectives = [
        "Predict possible career paths from technical skills.",
        "Identify missing skills for a selected career.",
        "Provide structured learning roadmaps.",
        "Recommend relevant learning topics.",
        "Present results through an interactive dashboard."
    ]
    for objective in objectives:
        st.write("✔️ " + objective)

    st.subheader("⚙️ Technologies Used")
    for technology in [
        "Python", "Streamlit", "Scikit-learn",
        "TF-IDF Vectorization", "K-Nearest Neighbors (KNN)",
        "Pandas", "Plotly"
    ]:
        st.write("• " + technology)

    st.subheader("🤖 Machine Learning Working")
    st.write(
        "TF-IDF converts skill text into numerical vectors. "
        "K-Nearest Neighbors compares the input vector with training "
        "examples and predicts the career label of nearby examples."
    )

    st.info(
        "The current model uses a small demonstration dataset generated "
        "from the career skill lists. Its predictions are not professionally validated."
    )

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption(
    "SkillSync AI | Intelligent Skill Gap Detection and "
    "Personalized Career Roadmap Recommendation System"
)
