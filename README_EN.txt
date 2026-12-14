# AI Activity Planner

An intelligent activity recommendation system that helps users discover suitable activities based on their preferences, budget, location, group size, and environmental conditions.

## Overview

AI Activity Planner is a machine learning-powered web application built with Python and Streamlit. It analyzes user preferences and recommends activities that best match their needs.

The application uses machine learning models to estimate the probability of a user choosing an activity and ranks recommendations based on their predicted suitability.

## Features

- Personalized activity recommendations
- Budget-based activity filtering
- Location and city preferences
- Group size customization
- Indoor and outdoor activity options
- Weather and weekend preferences
- Machine learning-based recommendation ranking
- Interactive web interface
- Recommendation results and data visualization

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Machine Learning

## Machine Learning

The project evaluates multiple classification algorithms:

- Logistic Regression
- Random Forest
- Extra Trees Classifier

The best-performing model is selected using cross-validation and ROC-AUC scoring.

The trained model is saved and reused by the application.

## Dataset

The project uses a structured activity dataset containing information such as:

- City and country
- Number of people
- Budget
- Primary interests
- Nature preferences
- Weather conditions
- Activity types
- Activity costs
- Observed user choices

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd AI-Activity-Planner
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```text
AI-Activity-Planner/
│
├── app.py
├── requirements.txt
├── activity_planner_dataset.csv
├── README.md
│
└── artifacts/
    ├── activity_planner_model.joblib
    └── model_metadata.joblib
```

*Note: The model artifacts are generated automatically when the application is run for the first time if they do not already exist.*

## Deployment

The application can be deployed online using Streamlit Community Cloud.

## Project Goal

The main goal of this project is to demonstrate how machine learning can be applied to personalized activity recommendation systems through an interactive web application.

---

**AI Activity Planner**  
*Machine Learning-Based Personalized Activity Recommendation System*