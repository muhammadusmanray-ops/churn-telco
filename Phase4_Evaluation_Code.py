# ==========================================
# PHASE 4: MODEL EVALUATION & COMPARISON
# ==========================================
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. Models ki list banayi (Aapke variables ke naam jo pehle use hue the)
models = {
    "Logistic Regression": log_model,
    "Random Forest": rf_model,
    "Gradient Boosting": gb_model
}

# 2. Results save karne ke liye khali list
results = []

# 3. Har model ko bari bari check kiya
for name, model_obj in models.items():
    # Predictions li
    y_pred = model_obj.predict(X_test)
    y_prob = model_obj.predict_proba(X_test)[:, 1] # Probability (ROC-AUC ke liye)
    
    # Marks calculate kiye
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    })

# 4. Khubsurat sa Table banaya aur print kiya
results_df = pd.DataFrame(results)
print("==========================================================")
print("                 MODEL COMPARISON TABLE                   ")
print("==========================================================")
print(results_df.round(4).to_string(index=False))
print("==========================================================\n")

# 5. Best Model (Logistic Regression) ka Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 4))
disp = ConfusionMatrixDisplay.from_estimator(
    log_model, 
    X_test, 
    y_test, 
    display_labels=['No Churn (Stay)', 'Churn (Leave)'],
    cmap='Blues',
    ax=ax
)
plt.title('Confusion Matrix - Logistic Regression')
plt.show()
