import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ALGORITHMS
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("E://Stress_Detection_Project/datasets/csv/Mental Health Survey Dataset/Mental Health Dataset.csv")

# DROP TIMESTAMP
df = df.drop("Timestamp", axis=1)

# DROP COUNTRY
df = df.drop("Country", axis=1)

# HANDLE MISSING VALUES
df = df.fillna("Unknown")

# REMOVE MAYBE VALUES
df = df[df["Growing_Stress"] != "Maybe"]

# TARGET VARIABLE
y = df["Growing_Stress"]

# FEATURES
X = df.drop("Growing_Stress", axis=1)

# CATEGORICAL COLUMNS
categorical_cols = X.columns

# =========================
# PREPROCESSING
# =========================

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# MODELS
# =========================

models = {
    "SVM": LinearSVC(max_iter=5000),

    "Naive Bayes": GaussianNB(),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        max_depth=10
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    )
}

best_accuracy = 0
best_model = None
best_model_name = ""

accuracies = {}

print("\n========================")
print("TRAINING MODELS")
print("========================\n")

# =========================
# TRAINING LOOP
# =========================

for name, classifier in models.items():

    # PIPELINE
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # SPECIAL CASE FOR NAIVE BAYES
    if name == "Naive Bayes":

        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        classifier.fit(X_train_processed, y_train)

        y_pred = classifier.predict(X_test_processed)

        accuracy = accuracy_score(y_test, y_pred)

    else:

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

    accuracies[name] = accuracy

    print(f"\n{name}")
    print("-" * 40)

    print(f"Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # SAVE BEST MODEL
    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model_name = name

        if name == "Naive Bayes":
            best_model = {
                "model": classifier,
                "preprocessor": preprocessor
            }
        else:
            best_model = model

# =========================
# SAVE BEST MODEL
# =========================

joblib.dump(best_model, "stress_model.pkl")

print("\n========================")
print(f"BEST MODEL: {best_model_name}")
print(f"BEST ACCURACY: {best_accuracy:.4f}")
print("========================")

# =========================
# ACCURACY GRAPH
# =========================

plt.figure(figsize=(8, 5))

plt.bar(accuracies.keys(), accuracies.values())

plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.title("Algorithm Accuracy Comparison")

plt.xticks(rotation=10)

plt.tight_layout()

plt.show()

# =========================
# CONFUSION MATRIX OF BEST MODEL
# =========================

if best_model_name == "Naive Bayes":

    final_predictions = best_model["model"].predict(
        preprocessor.transform(X_test)
    )

else:

    final_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, final_predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(values_format='d')

plt.title(f"Confusion Matrix - {best_model_name}")

plt.show()
