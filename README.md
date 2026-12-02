# SkillSync AI – AI-Powered Career Recommendation System

## Overview

SkillSync AI is an AI-powered career recommendation application designed to help users explore suitable career opportunities based on career-related training data. It uses Machine Learning and Natural Language Processing techniques to process information and generate career recommendations.

The project uses a K-Nearest Neighbors (KNN) model and TF-IDF vectorization to support its recommendation functionality.

## Problem Statement

Students and job seekers often find it difficult to identify career paths that align with their skills and interests. SkillSync AI aims to simplify career exploration through a machine-learning-based recommendation system.

## Objectives

- Develop an AI-based career recommendation application.
- Apply machine learning techniques to career-related data.
- Use NLP-based text vectorization.
- Provide an interactive user interface.
- Help users explore relevant career options.

## Features

- Interactive Streamlit application.
- Machine Learning-based recommendation system.
- K-Nearest Neighbors (KNN) model.
- TF-IDF text vectorization.
- Career training dataset integration.
- Pre-trained model loading.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| KNN | Recommendation model |
| Pandas | Data processing |
| Pickle | Saving trained model files |

## Project Structure

```text
SkillSync_AI_Complete/
│
├── data/
│   └── career_training_data.csv
│
├── model/
│   ├── knn_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── training_data.csv
│
├── streamlit_app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## System Architecture

1. **Dataset:** Career-related training data is stored in CSV format.
2. **Preprocessing:** Text data is processed for machine learning.
3. **Feature Extraction:** TF-IDF converts text into numerical features.
4. **Model Training:** KNN is trained using the prepared data.
5. **Model Storage:** The trained model and vectorizer are saved as pickle files.
6. **Application:** Streamlit provides the interactive application interface.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/bandishanmukhapriya16-coder/SkillSync-AI
```

### 2. Navigate to the Project Folder

```bash
cd SkillSync_AI_Complete
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**Windows:**

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the Model (Optional)

```bash
python train_model.py
```

### 7. Run the Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser.

## Machine Learning Details

**Algorithm:** K-Nearest Neighbors (KNN)

**Feature Extraction:** TF-IDF Vectorization

**Model Files:**
- `knn_model.pkl` – Saved KNN model.
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer.
- `training_data.csv` – Training data used by the project.

## Future Enhancements

- Add user authentication.
- Integrate a larger career dataset.
- Improve recommendation accuracy.
- Add personalized career roadmaps.
- Include skill-gap analysis.
- Deploy the application online.

## Conclusion

SkillSync AI demonstrates how Machine Learning and Natural Language Processing can be applied to career exploration. By combining TF-IDF vectorization, KNN, and Streamlit, the project provides an interactive foundation for AI-powered career recommendations.

## Author

**Shanmukha Priya Bandi**

B.Tech – Computer Science and Engineering

Sai University, Chennai

## License

This project is developed for educational and academic purposes.
