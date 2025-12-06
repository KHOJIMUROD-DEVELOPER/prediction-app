# 1️⃣ Imports
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# 2️⃣ Streamlit app title
st.title("Customer Default Prediction App 🏦")

# 3️⃣ Load dataset
df = pd.read_csv("merged_clean.csv")
st.write("Dataset loaded successfully. Sample data:")
st.dataframe(df.head())

# 4️⃣ Feature engineering
if "credit_usage_amount" in df.columns:
    df["credit_usage_amount"] = pd.to_numeric(df["credit_usage_amount"], errors="coerce")
if "total_credit_limit" in df.columns:
    df["total_credit_limit"] = pd.to_numeric(df["total_credit_limit"], errors="coerce")

if "credit_usage_amount" in df.columns and "total_credit_limit" in df.columns:
    df["credit_utilization"] = df["credit_usage_amount"] / df["total_credit_limit"]
if "credit_utilization" in df.columns:
    df["credit_utilization"].replace([np.inf, -np.inf], np.nan, inplace=True)

st.write("Feature engineering done. Sample:")
st.dataframe(df.head())

# 5️⃣ Target & predictors
target = "default"
X = df.drop(columns=[target])
y = df[target]

# 6️⃣ Numeric & categorical features
num_feats = X.select_dtypes(include=["number"]).columns.tolist()
cat_feats = X.select_dtypes(include=["object", "category"]).columns.tolist()
cat_ohe = [c for c in cat_feats if X[c].nunique() <= 20]

st.write(f"Numeric features: {num_feats}")
st.write(f"Categorical features (low-cardinality): {cat_ohe}")

# 7️⃣ Preprocessor
preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_feats),
    
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), cat_ohe)
], remainder="drop")

# 8️⃣ Streamlit user input form
st.header("Enter customer details for prediction:")

user_input = {}

st.subheader("Numeric Features")
for col in num_feats:
    val = st.number_input(f"{col}", value=float(X[col].median()))
    user_input[col] = val

# Visual squares for numeric inputs
st.subheader("Feature Comparison with Dataset Medians")
median_vals = X[num_feats].median()

for col in num_feats:
    median_val = median_vals[col]
    user_val = user_input[col]
    
    # Determine color based on value relative to median
    if user_val < median_val * 0.9:
        color = "#4CAF50"  # green (low)
    elif user_val > median_val * 1.1:
        color = "#ff4b4b"  # red (high)
    else:
        color = "#FFEB3B"  # yellow (around median)
    
    st.markdown(f"""
    <div style='display:flex; align-items:center; margin-bottom:5px'>
        <div style='width:20px; height:20px; background-color:{color}; margin-right:10px; border-radius:3px'></div>
        <div>{col}: {user_val} (median: {median_val})</div>
    </div>
    """, unsafe_allow_html=True)

# Categorical inputs
if cat_ohe:
    st.subheader("Categorical Features")
    for col in cat_ohe:
        options = X[col].dropna().unique().tolist()
        val = st.selectbox(f"{col}", options)
        user_input[col] = val

input_df = pd.DataFrame([user_input])


# 9️⃣ Train Logistic Regression model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
model.fit(X, y)

# 1️⃣0️⃣ Prediction button
if st.button("Predict Default Probability"):
    pred_proba = model.predict_proba(input_df)[:,1][0]
    
    # Display result in colored rectangle
    if pred_proba >= 0.5:
        st.markdown(f"""
        <div style='padding:20px; background-color:#ff4b4b; color:white; border-radius:15px; text-align:center; font-size:20px'>
            ⚠️ High Risk! Predicted default probability: {pred_proba:.2f}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style='padding:20px; background-color:#4CAF50; color:white; border-radius:15px; text-align:center; font-size:20px'>
            ✅ Low Risk! Predicted default probability: {pred_proba:.2f}
        </div>
        """, unsafe_allow_html=True)
    
    # Additional information
    st.markdown("""
    <div style='margin-top:20px; padding:10px; background-color:#f0f0f0; border-radius:10px'>
    ℹ️ This probability indicates the likelihood that the customer will default.  
    Values close to 1 indicate higher risk, while values close to 0 indicate lower risk.  
    Use this as a guidance for decision-making.
    </div>
    """, unsafe_allow_html=True)
