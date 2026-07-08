# Telco Customer Churn Prediction

This project predicts whether a customer will churn (leave the telecom company) based on their demographics, subscribed services, and account information. 

## Features
- **Data Preprocessing & EDA**: A Jupyter notebook exploring the data, handling missing values, and visualizing trends.
- **Machine Learning Model**: A trained classification model to predict the probability of churn.
- **FastAPI Backend**: A RESTful API that loads the model and serves predictions.
- **Streamlit Frontend**: An interactive, user-friendly web dashboard for real-time predictions.
- **Gradio Frontend**: An alternative, simple UI for quick testing.

## Project Structure
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`: The dataset used for training.
- `churn.ipynb` / `.ipynb`: Jupyter Notebook containing Exploratory Data Analysis (EDA), data preprocessing, and model training.
- `model.pkl`: The saved, pre-trained Machine Learning model.
- `api.py`: FastAPI application serving as the backend to make predictions.
- `frontend.py`: Streamlit web dashboard.
- `frontend_gradio.py`: Alternative Gradio web interface.
- `Phase4_Evaluation_Code.py`: Code containing evaluation metrics like Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
- `requirements.txt`: Python dependencies required to run the project.

## Setup Instructions

### 1. Install Dependencies
Open your terminal/command prompt and run the following command to install all required libraries:
```bash
pip install -r requirements.txt
```

### 2. Run the Backend (FastAPI)
You need to start the backend server first so it can serve predictions. Run this in your terminal:
```bash
uvicorn api:app --reload
```
The API will run at `http://127.0.0.1:8000`. You can test it directly via the Swagger UI at `http://127.0.0.1:8000/docs`.

### 3. Run the Frontend (Streamlit)
Open a **new terminal tab** and run the Streamlit app:
```bash
streamlit run frontend.py
```
This will automatically open your web browser to `http://localhost:8501`, where you can use the Churn Predictor Dashboard.

### Alternative: Run Gradio Frontend
If you want to use the Gradio UI instead, run:
```bash
python frontend_gradio.py
```

## Evaluation Metrics
The model is evaluated using standard classification metrics:
- **Accuracy**: Overall correctness of the model.
- **Precision**: How many of the predicted churns were actual churns.
- **Recall**: How many of the actual churns were successfully identified.
Screenshots of the evaluation results and the frontend UI are included in the presentation/submission.

## Screenshots

Here is a glimpse of our Streamlit Web Dashboard:

### 1. Dashboard Form
!["Dashboard Top View"](Screenshot%202026-07-07%20221439.jpg)

### 2. High Risk Customer Prediction
!["High Risk Prediction"](Screenshot%202026-07-07%20221514.jpg)

### 3. Safe Customer Prediction
!["Safe Prediction"](Screenshot%202026-07-07%20221534.jpg)
