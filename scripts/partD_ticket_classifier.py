import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

tickets = pd.read_csv("data/tickets.csv")
print("Total tickets:", len(tickets))
print("Category counts:\n", tickets["category"].value_counts().to_string())

X_train, X_test, y_train, y_test = train_test_split(
    tickets["text"],
    tickets["category"],
    test_size=0.2,
    stratify=tickets["category"],
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "TF-IDF + LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "TF-IDF + LinearSVC": LinearSVC(random_state=42),
    "TF-IDF + MultinomialNB": MultinomialNB(),
}

cv_rows = []
best_name, best_pipe, best_cv_f1 = None, None, -1.0

for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("clf", clf),
    ])
    acc = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean())
    mf1 = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro").mean())
    cv_rows.append({"model": name, "cv_accuracy": round(acc, 4), "cv_macro_f1": round(mf1, 4)})
    if mf1 > best_cv_f1:
        best_cv_f1 = mf1
        best_name = name
        best_pipe = pipe

cv_df = pd.DataFrame(cv_rows)
print("\n5-fold Stratified CV (training tickets only):")
print(cv_df.to_string(index=False))

# Fit winner on full training split and evaluate ONCE on held-out test tickets
best_pipe.fit(X_train, y_train)
y_pred = best_pipe.predict(X_test)
test_acc = round(float(accuracy_score(y_test, y_pred)), 4)
test_f1 = round(float(f1_score(y_test, y_pred, average="macro")), 4)

print(f"\nChampion: {best_name}")
print(f"Held-out test ({len(X_test)} tickets) -> Accuracy: {test_acc} | Macro F1: {test_f1}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, digits=4))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Save classifier and CV results
joblib.dump(best_pipe, "models/ticket_classifier.joblib")
cv_df.to_csv("experiments/ticket_classifier_cv.csv", index=False)

# Quick sanity test on unseen phrases
samples = [
    "my biryani arrived ice cold and stale",
    "UPI took money twice but no order placed",
    "rider is stuck for 45 minutes",
]
preds = best_pipe.predict(samples)
print("\nSample predictions:")
for text, cat in zip(samples, preds):
    print(f"  '{text}' -> {cat}")

print("\nSaved models/ticket_classifier.joblib.")