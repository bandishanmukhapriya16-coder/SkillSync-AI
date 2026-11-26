# SkillSync AI — Complete Streamlit Project

## Features
- Machine-learning career prediction (TF-IDF + K-nearest neighbors)
- Skill gap analysis for 12 career roles
- Personalized learning roadmap
- Course/resource recommendations
- Persistent CSV analysis history
- PDF report generation
- Lavender and purple Streamlit dashboard

## Requirements
- Windows 10/11
- Python 3.10 or newer
- VS Code (recommended)

## Run on Windows PowerShell

Open this project folder in VS Code, then run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The app automatically trains and saves the ML model the first time it starts if the model files are missing.

## Train the model manually
```powershell
python train_model.py
```

## Project structure

```text
SkillSync_AI_Complete/
├── streamlit_app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── career_training_data.csv
└── model/
    └── (model files are generated automatically)
```

## How to use
1. Open **Career Analysis** and enter comma-separated skills, e.g. `Python, SQL, Excel`.
2. Click **Predict My Career**.
3. Open **Skill Gap Analysis**, choose a target career, and click **Analyze Skill Gap**.
4. Open **Learning Roadmap** to see learning steps.
5. Open **Course Recommendations** for resources.
6. Open **Analysis History** to review saved analyses.
7. Open **PDF Report** to download the current analysis.

## Important note
The included training dataset is a small, curated educational example (48 profiles across 12 roles). Model predictions are demonstrations, not professional career assessments. Skill match percentage is calculated from the listed skills for the selected target career; it is not the ML model's accuracy.
