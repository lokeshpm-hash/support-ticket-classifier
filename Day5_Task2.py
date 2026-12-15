
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ----------------------------------
# 1. Load dataset
# ----------------------------------

train_df = pd.read_csv(
    r"C:\python\Week3_Assessment\train.csv"
)

validation_df = pd.read_csv(
    r"C:\python\Week3_Assessment\validation.csv"
)

print("Training data shape:", train_df.shape)
print("Validation data shape:", validation_df.shape)


# ----------------------------------
# 2. Separate input and target labels
# ----------------------------------

X_train = train_df["text"].fillna("")
X_val = validation_df["text"].fillna("")

targets = ["category", "priority"]

models = {}
all_errors = []


# ----------------------------------
# 3. Define TF-IDF and Logistic Regression
# ----------------------------------

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])


# ----------------------------------
# 4. Hyperparameter tuning
# ----------------------------------

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1, 10]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ----------------------------------
# 5. Train separate models
# ----------------------------------

for target in targets:

    print("\n" + "=" * 50)
    print("TRAINING MODEL FOR:", target.upper())
    print("=" * 50)

    y_train = train_df[target]
    y_val = validation_df[target]

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    models[target] = best_model

    print("\nBest parameters:")
    print(grid_search.best_params_)

    print("\nBest cross-validation Macro F1:")
    print(grid_search.best_score_)


    # ----------------------------------
    # 6. Validation predictions
    # ----------------------------------

    y_pred = best_model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    macro_f1 = f1_score(
        y_val,
        y_pred,
        average="macro"
    )

    print("\nValidation Accuracy:", accuracy)
    print("Validation Macro F1:", macro_f1)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))


    # ----------------------------------
    # 7. Error analysis
    # ----------------------------------

    probabilities = best_model.predict_proba(X_val)

    confidence = probabilities.max(axis=1)

    for i in range(len(y_val)):

        if y_val.iloc[i] != y_pred[i]:

            all_errors.append({
                "target": target,
                "ticket": X_val.iloc[i],
                "actual": y_val.iloc[i],
                "predicted": y_pred[i],
                "confidence": confidence[i]
            })


# ----------------------------------
# 8. Display 10 most confusing examples
# ----------------------------------

print("\n" + "=" * 50)
print("TOP 10 MOST CONFUSING TICKET EXAMPLES")
print("=" * 50)

if all_errors:

    errors_df = pd.DataFrame(all_errors)

    errors_df = errors_df.sort_values(
        by="confidence",
        ascending=True
    )

    print(
        errors_df.head(10).to_string(index=False)
    )

else:
    print("No incorrect predictions found on validation data.")


# ----------------------------------
# 9. Save trained models
# ----------------------------------

output_path = (
    r"C:\python\deep_learning\ticket_baseline_models.joblib"
)

joblib.dump(models, output_path)

print("\nModels saved successfully!")
print("Saved location:", output_path)
