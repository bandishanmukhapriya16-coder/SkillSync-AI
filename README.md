# SkillSync AI – Intelligent Skill Gap Detection and Personalized Career Roadmap Recommendation System

## 1. Project Overview

SkillSync AI is an AI-powered career guidance application designed to help students identify their skills, understand skill gaps, and explore suitable career opportunities.

The system uses Machine Learning to predict a suitable career domain based on the skills entered by the user. It compares the user's existing skills with the skills required for the selected career and provides a personalized learning roadmap and course recommendations.

The application is developed using Python and Streamlit, providing an interactive and user-friendly dashboard.

## 2. Objectives

- Identify suitable career domains based on user skills.
- Predict career paths using Machine Learning.
- Analyze existing skills and identify missing skills.
- Calculate skill match percentage.
- Generate personalized learning roadmaps.
- Recommend relevant courses and learning resources.
- Help students make informed career decisions.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application and dashboard |
| Pandas | Data handling and processing |
| Scikit-learn | Machine Learning |
| TF-IDF Vectorizer | Text feature extraction |
| K-Nearest Neighbors (KNN) | Career prediction |
| Plotly | Data visualization |

## 4. Key Features

### Career Prediction
Predicts a suitable career domain based on the skills entered by the user.

### Skill Gap Analysis
Compares existing user skills with the skills required for a career and identifies missing skills.

### Skill Match Percentage
Displays the percentage of matching skills to help users understand their current skill alignment.

### Personalized Learning Roadmap
Provides a structured learning path to help users develop the missing skills.

### Course Recommendations
Suggests relevant courses and learning resources for improving skills.

### Interactive Dashboard
Provides visual representations of skill analysis and career recommendations.

### Prediction History
Maintains prediction results during the application session and allows users to download the history as a CSV file.

## 5. Machine Learning Approach

The project uses the following Machine Learning techniques:

1. **TF-IDF Vectorization:** Converts textual skill information into numerical features.
2. **K-Nearest Neighbors (KNN):** Predicts a suitable career domain by comparing the user's skill profile with available career profiles.
3. **Skill Gap Analysis:** Identifies the difference between the user's current skills and the skills required for the predicted career.

## 6. Project Structure

```text
SkillSync_AI/
│
├── streamlit_app.py
├── README.md
```

## 7. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd SkillSync_AI
```

### Step 3: Install Required Libraries

```bash
pip install streamlit pandas plotly scikit-learn
```

### Step 4: Run the Application

```bash
python -m streamlit run streamlit_app.py
```

### Step 5: Open in Browser

The application will run locally at:

```text
http://localhost:8501
```

## 8. How to Use

1. Open the SkillSync AI application.
2. Enter your skills in the input section.
3. Select or explore the predicted career domain.
4. View your skill match percentage.
5. Identify missing skills through skill gap analysis.
6. Explore the personalized learning roadmap.
7. Review recommended courses and resources.
8. Download your prediction history if required.

## 9. Future Enhancements

- Integration with real-world job market datasets.
- Advanced career recommendation models.
- Resume analysis and skill extraction.
- Integration with online learning platforms.
- Personalized recommendations based on career interests.
- Job-role matching and placement assistance.

## 10. Conclusion

SkillSync AI aims to bridge the gap between students' existing skills and industry requirements. By combining Machine Learning, skill gap analysis, and personalized learning recommendations, the application helps students explore career opportunities and plan their professional development.

---

**Project Name:** SkillSync AI

**Project Title:** Intelligent Skill Gap Detection and Personalized Career Roadmap Recommendation System

**Domain:** Artificial Intelligence and Machine Learning

**Developed Using:** Python and Streamlit
