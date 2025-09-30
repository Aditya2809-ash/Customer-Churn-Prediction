# 📉 Customer Churn Prediction – Python Project  

## 📌 Project Overview  
This project uses **Python and machine learning** to predict whether a customer will churn (leave a service).  
Churn prediction is critical for businesses to retain customers and reduce revenue loss.  
The model was built using **logistic regression** on a telecom dataset.  

---

## 🛠️ Tools & Technologies  
- Python (Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn)  
- Jupyter Notebook  
- Dataset: [Telco Customer Churn Dataset – Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn)  

---

## 📂 Project Workflow  

### 1. Data Preprocessing  
- Loaded dataset and handled missing values  
- Encoded categorical variables (Yes/No → 1/0, gender → binary)  
- Scaled numerical features for better model performance  

### 2. Exploratory Data Analysis (EDA)  
- Visualized churn distribution (26.5% churn rate)  
- Found **contract length and monthly charges** as key churn drivers  
- Customers with month-to-month contracts churned more  

### 3. Model Development  
- Split dataset into training (80%) and test (20%) sets  
- Built a **Logistic Regression model**  
- Evaluated with Accuracy, Precision, Recall, and F1-score  

### 4. Results  
- Accuracy: **82%**  
- Contract type and monthly charges were top predictors  
- Insights: Retention campaigns should target short-term contract customers  

---

## 📊 Sample Code  

```python
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("Telco-Customer-Churn.csv")

# Encode categorical columns
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Split features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.show()
```

## 🚀 Key Insights  
✔️ Customers with **month-to-month contracts** are more likely to churn  
✔️ **Higher monthly charges** increase churn risk  
✔️ Customers with **longer tenure** are less likely to churn  
✔️ Predictive model achieved **82% accuracy**  

---

## 📈 Future Improvements  
- Try advanced models: Random Forest, XGBoost, Neural Networks  
- Add feature engineering (customer demographics, payment history)  
- Deploy model with Flask/Django for real-time churn prediction

## 👩‍💻 Author  

**Aditya Shibe**  
📍 MS in Business Analytics & AI, University of Texas at Dallas  
🔗 [LinkedIn](https://www.linkedin.com/in/adityashibe/)  
✉️ [Email](mailto:aditya.shibe@gmail.com)  
