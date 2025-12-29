import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print('Script started', flush=True)

# ---- Configuration ----
data_path = 'C:/Users/hp/Downloads/archive'  # Update this to the CSV file or folder that contains the CSV

# Load data (robust)
if os.path.isdir(data_path):
    # find the first CSV file in the directory
    candidates = [os.path.join(data_path, f) for f in os.listdir(data_path) if f.lower().endswith('.csv')]
    if not candidates:
        raise FileNotFoundError(f"No CSV files found in directory: {data_path}")
    df = pd.read_csv(candidates[0])
elif os.path.isfile(data_path):
    df = pd.read_csv(data_path)
else:
    raise FileNotFoundError(f"Data path does not exist: {data_path}")

# Basic info
print("Dataset shape:", df.shape, flush=True)
print("\nColumns:", df.columns.tolist(), flush=True)
print("\nMissing values:\n", df.isnull().sum(), flush=True)

# Normalize column names and helper to find columns by keywords
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
print("Normalized columns:", df.columns.tolist(), flush=True)

def find_col(*keywords):
    for c in df.columns:
        if all(k in c for k in keywords):
            return c
    return None

# Drop id column if exists
id_col = find_col('loan', 'id') or find_col('id')
if id_col:
    df.drop(id_col, axis=1, inplace=True)

# Fill missing values (generic)
for col in df.columns:
    if df[col].isnull().any():
        if df[col].dtype == 'O':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

# Dependents: normalize and convert to numeric
dep_col = find_col('depend')
if dep_col:
    df[dep_col] = df[dep_col].astype(str).str.replace('+', '', regex=False)
    df[dep_col] = pd.to_numeric(df[dep_col], errors='coerce')
    df[dep_col] = df[dep_col].fillna(df[dep_col].median())

# Map common categorical columns if present
col_map = {
    find_col('gender'): {'male':1,'female':0},
    find_col('married'): {'yes':1,'no':0},
    find_col('education'): {'graduate':1,'not_graduate':0,'not graduate':0},
    find_col('self_employed'): {'yes':1,'no':0},
    find_col('property','area'): {'rural':0,'semiurban':1,'urban':2},
}
for col, mp in col_map.items():
    if col and col in df.columns:
        df[col] = df[col].astype(str).map(lambda x: mp.get(x.strip().lower(), np.nan)).astype(float)

# Feature engineering: compute total income if possible
app_col = find_col('applicant','income') or find_col('income','applicant') or find_col('income','annum') or find_col('income')
coapp_col = find_col('coapplicant','income')
if app_col and coapp_col:
    df['total_income'] = df[app_col].astype(float) + df[coapp_col].astype(float)
    if app_col in df.columns and coapp_col in df.columns:
        df.drop([app_col, coapp_col], axis=1, inplace=True)
elif app_col:
    df['total_income'] = df[app_col].astype(float)

loan_amount_col = find_col('loan','amount') or find_col('loan_amount') or find_col('loan','amt')
loan_term_col = find_col('loan','term') or find_col('loan_term')
if loan_amount_col and loan_term_col:
    df['emi'] = df[loan_amount_col].astype(float) / df[loan_term_col].astype(float).replace(0, np.nan)
    df['emi'] = df['emi'].fillna(df['emi'].median())
    if 'total_income' in df.columns:
        df['balance_income'] = df['total_income'] - df['emi'] * 1000

# Detect target column
target_candidates = [c for c in df.columns if 'loan' in c and 'status' in c]
if not target_candidates:
    raise KeyError(f"No target column found. Available columns: {df.columns.tolist()}")
target = target_candidates[0]
print("Detected target column:", target, "unique values:", df[target].unique(), flush=True)

# Convert target to numeric
if df[target].dtype == 'O':
    vals = df[target].astype(str).str.strip().str.upper()
    positive = set(['Y','YES','APPROVED','ACCEPTED','1','TRUE'])
    df[target] = vals.apply(lambda x: 1 if x in positive or (x.isdigit() and int(x) == 1) else 0)
else:
    df[target] = pd.to_numeric(df[target], errors='coerce').fillna(0).astype(int)

# Convert any remaining object columns (except target) to dummies
obj_cols = df.select_dtypes(include=['object']).columns.tolist()
obj_cols = [c for c in obj_cols if c != target]
if obj_cols:
    df = pd.get_dummies(df, columns=obj_cols, drop_first=True)

# Ensure no missing values remain
if df.isnull().any().any():
    print("Warning: remaining missing values found, filling numeric with median.", flush=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Prepare features and target
X = df.drop(target, axis=1)
y = df[target].astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Evaluate
print("\nRandom Forest Accuracy:", accuracy_score(y_test, y_pred_rf), flush=True)
print("\nClassification Report:", flush=True)
print(classification_report(y_test, y_pred_rf), flush=True)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Confusion Matrix - Random Forest')
plt.savefig('confusion_matrix.png', bbox_inches='tight')
print("Saved confusion matrix to confusion_matrix.png", flush=True)
plt.close()

# Feature importance
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.sort_values().plot(kind='barh')
plt.title('Feature Importance')
plt.savefig('feature_importance.png', bbox_inches='tight')
print("Saved feature importance to feature_importance.png", flush=True)
plt.close()
