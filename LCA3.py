from ucimlrepo import fetch_ucirepo

# fetch dataset
bank_marketing = fetch_ucirepo(id=222)

# data (as pandas dataframes)
X = bank_marketing.data.features
y = bank_marketing.data.targets

# metadata
print(bank_marketing.metadata)

# variable information
print(bank_marketing.variables)


# ============================
# IMPORT LIBRARIES
# ============================
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier


# ============================
# LOAD DATA
# ============================
bank_marketing = fetch_ucirepo(id=222)

X = bank_marketing.data.features
y = bank_marketing.data.targets['y']   # extract target column


# ============================
# SIMPLE EDA
# ============================
print("\n--- HEAD OF DATA ---")
print(X.head())

print("\n--- DATA INFO ---")
print(X.info())

print("\n--- TARGET DISTRIBUTION ---")
print(y.value_counts())

# Bar plot of target
sns.countplot(x=y)
plt.title("Term Deposit Subscription Distribution (y)")
plt.show()


# ============================
# MANUAL FEATURE SELECTION
# ============================
selected_features = [
    'age', 'job', 'marital', 'education', 'balance',
    'housing', 'loan', 'contact', 'duration', 'campaign'
]

X = X[selected_features]


# ============================
# PREPROCESSING
# ============================
numeric_features = ['age', 'balance', 'duration', 'campaign']
categorical_features = ['job', 'marital', 'education', 'housing', 'loan', 'contact']

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# ============================
# MODEL PIPELINE
# ============================
model = RandomForestClassifier(random_state=42)

clf = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", model)
])


# ============================
# TRAIN / TEST SPLIT
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ============================
# TRAIN MODEL
# ============================
clf.fit(X_train, y_train)


# ============================
# EVALUATION
# ============================
y_pred = clf.predict(X_test)

print("\n--- MODEL ACCURACY ---")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))

