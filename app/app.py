import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# FIND PROJECT ROOT & LOAD CSV
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(BASE_DIR, "data", "placementdata.csv")

print("Loading file from:")
print(csv_path)

df = pd.read_csv(csv_path)

# ==========================================
# BASIC INFORMATION
# ==========================================

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATASET INFO =====")
print(df.info())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# ==========================================
# CLEAN DATA
# ==========================================

df.dropna(inplace=True)

# ==========================================
# CHECK COLUMN NAMES
# ==========================================

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

# ==========================================
# ENCODE TARGET COLUMN
# ==========================================

encoder = LabelEncoder()
df["PlacementStatus"] = encoder.fit_transform(df["PlacementStatus"])

# ==========================================
# EDA
# ==========================================

images_dir = os.path.join(BASE_DIR, "images")
os.makedirs(images_dir, exist_ok=True)

plt.figure(figsize=(6, 4))
sns.countplot(x="PlacementStatus", data=df)
plt.title("Placement Status Distribution")
plt.savefig(os.path.join(images_dir, "placement_distribution.png"))
plt.close()

plt.figure(figsize=(6, 4))
sns.histplot(df["CGPA"], bins=20, kde=True)
plt.title("CGPA Distribution")
plt.savefig(os.path.join(images_dir, "cgpa_distribution.png"))
plt.close()

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df[
    [
        "CGPA",
        "Internships",
        "Projects",
        "AptitudeTestScore",
        "SoftSkillsRating",
    ]
]

y = df["PlacementStatus"]

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# MODEL TRAINING
# ==========================================

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ==========================================
# PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL ACCURACY =====")
print(f"{accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(images_dir, "confusion_matrix.png"))
plt.close()

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.coef_[0]
    }
)

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance)

plt.figure(figsize=(8, 5))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")
plt.savefig(os.path.join(images_dir, "feature_importance.png"))
plt.close()

# ==========================================
# SAMPLE PREDICTION
# ==========================================

sample_student = pd.DataFrame(
    {
        "CGPA": [8.5],
        "Internships": [2],
        "Projects": [3],
        "AptitudeTestScore": [85],
        "SoftSkillsRating": [4]
    }
)

prediction = model.predict(sample_student)


if prediction[0] == 1:
    print("Student is likely to be PLACED")
else:
    print("Student is likely NOT TO BE PLACED")


plt.figure(figsize=(10,6))

sns.heatmap(
    df.select_dtypes(include='number').corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.tight_layout()

plt.savefig(os.path.join(images_dir, "correlation_heatmap.png"))
plt.close()
plt.figure(figsize=(8,5))

sns.boxplot(
    x='PlacementStatus',
    y='CGPA',
    data=df
)

plt.title("CGPA vs Placement")

plt.savefig(os.path.join(images_dir, "cgpa_vs_placement.png"))
plt.close()
plt.figure(figsize=(8,5))

sns.histplot(
    df['AptitudeTestScore'],
    bins=20,
    kde=True
)

plt.title("Aptitude Test Score Distribution")

plt.savefig(os.path.join(images_dir, "aptitude_distribution.png"))
plt.close()
plt.figure(figsize=(8,5))

sns.boxplot(
    x='PlacementStatus',
    y='Internships',
    data=df
)

plt.title("Internships vs Placement")

plt.savefig(os.path.join(images_dir, "internships_vs_placement.png"))
plt.close()
plt.figure(figsize=(8,5))

sns.boxplot(
    x='PlacementStatus',
    y='Projects',
    data=df
)

plt.title("Projects vs Placement")

plt.savefig(os.path.join(images_dir, "projects_vs_placement.png"))
plt.close()
sns.pairplot(
    df,
    hue='PlacementStatus'
)

plt.savefig(os.path.join(images_dir, "pairplot.png"))
plt.close()
from sklearn.metrics import roc_curve, auc

y_prob = model.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, y_prob)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1])

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig(os.path.join(images_dir, "roc_curve.png"))
plt.close()