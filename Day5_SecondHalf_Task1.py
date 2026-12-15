
import os
import time
import inspect
import joblib
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score


# ==================================================
# 1. FILE PATHS AND SETTINGS
# ==================================================

DATA_DIR = r"C:\python\deep_learning"
OUTPUT_DIR = r"C:\python\deep_learning"

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "validation.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

DISTILBERT_DIR = os.path.join(
    OUTPUT_DIR, "distilbert_category_model"
)

BASE_MODEL = "distilbert-base-uncased"

TEXT_COLUMN = "text"
TARGET_COLUMN = "category"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 2


# ==================================================
# 2. LOAD DATA
# ==================================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df[TEXT_COLUMN].fillna("").astype(str)
X_val = val_df[TEXT_COLUMN].fillna("").astype(str)
X_test = test_df[TEXT_COLUMN].fillna("").astype(str)

y_train = train_df[TARGET_COLUMN]
y_val = val_df[TARGET_COLUMN]
y_test = test_df[TARGET_COLUMN]

print("Training rows:", len(train_df))
print("Validation rows:", len(val_df))
print("Test rows:", len(test_df))


# ==================================================
# 3. TRAIN TF-IDF BASELINE
#    Same approach as Task 2
# ==================================================

print("\nTraining TF-IDF baseline...")

baseline_pipeline = Pipeline([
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

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1, 10]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

baseline_search = GridSearchCV(
    baseline_pipeline,
    param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

baseline_start = time.perf_counter()

baseline_search.fit(X_train, y_train)

baseline_training_time = (
    time.perf_counter() - baseline_start
)

baseline_model = baseline_search.best_estimator_

print("Baseline best parameters:", baseline_search.best_params_)
print("Baseline training time:", round(baseline_training_time, 2), "seconds")


# ==================================================
# 4. PREPARE DISTILBERT LABELS
# ==================================================

labels = sorted(y_train.unique())

label2id = {
    label: index
    for index, label in enumerate(labels)
}

id2label = {
    index: label
    for label, index in label2id.items()
}

y_train_encoded = y_train.map(label2id)
y_val_encoded = y_val.map(label2id)
y_test_encoded = y_test.map(label2id)


# ==================================================
# 5. LOAD DISTILBERT TOKENIZER
# ==================================================

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)


# ==================================================
# 6. CREATE PYTORCH DATASET
# ==================================================

class TicketDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):

        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=MAX_LENGTH
        )

        encoding["labels"] = int(self.labels[index])

        return encoding


train_dataset = TicketDataset(
    X_train,
    y_train_encoded,
    tokenizer
)

val_dataset = TicketDataset(
    X_val,
    y_val_encoded,
    tokenizer
)

test_dataset = TicketDataset(
    X_test,
    y_test_encoded,
    tokenizer
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ==================================================
# 7. LOAD PRETRAINED DISTILBERT MODEL
# ==================================================

print("\nLoading pretrained DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)


# ==================================================
# 8. DEFINE METRICS
# ==================================================

def compute_metrics(eval_pred):

    predictions, true_labels = eval_pred

    predictions = np.argmax(predictions, axis=1)

    return {
        "accuracy": accuracy_score(
            true_labels,
            predictions
        ),
        "macro_f1": f1_score(
            true_labels,
            predictions,
            average="macro"
        )
    }


# ==================================================
# 9. TRAIN DISTILBERT USING TRAINER API
# ==================================================

training_parameters = {
    "output_dir": os.path.join(OUTPUT_DIR, "training_output"),
    "num_train_epochs": EPOCHS,
    "per_device_train_batch_size": BATCH_SIZE,
    "per_device_eval_batch_size": BATCH_SIZE,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "logging_steps": 10,
    "save_strategy": "no",
    "report_to": [],
}

# Support both older and newer Transformers versions
training_signature = inspect.signature(
    TrainingArguments.__init__
).parameters

if "eval_strategy" in training_signature:
    training_parameters["eval_strategy"] = "epoch"
else:
    training_parameters["evaluation_strategy"] = "epoch"

training_args = TrainingArguments(
    **training_parameters
)

trainer_parameters = {
    "model": model,
    "args": training_args,
    "train_dataset": train_dataset,
    "eval_dataset": val_dataset,
    "data_collator": data_collator,
    "compute_metrics": compute_metrics
}

# Support both older and newer Trainer versions
trainer_signature = inspect.signature(
    Trainer.__init__
).parameters

if "processing_class" in trainer_signature:
    trainer_parameters["processing_class"] = tokenizer
else:
    trainer_parameters["tokenizer"] = tokenizer

trainer = Trainer(**trainer_parameters)

print("\nFine-tuning DistilBERT...")

distilbert_start = time.perf_counter()

trainer.train()

distilbert_training_time = (
    time.perf_counter() - distilbert_start
)

print(
    "DistilBERT training time:",
    round(distilbert_training_time, 2),
    "seconds"
)


# ==================================================
# 10. SAVE FINE-TUNED DISTILBERT
# ==================================================

trainer.save_model(DISTILBERT_DIR)
tokenizer.save_pretrained(DISTILBERT_DIR)

print("\nDistilBERT model saved to:", DISTILBERT_DIR)


# ==================================================
# 11. EVALUATE BOTH MODELS
# ==================================================

def evaluate_model(model_name, y_true, predictions):

    accuracy = accuracy_score(y_true, predictions)

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro"
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    }


results = []

for split_name, X, y in [
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test)
]:

    print("\n" + "=" * 55)
    print(split_name.upper(), "RESULTS")
    print("=" * 55)

    # TF-IDF prediction time and predictions
    start = time.perf_counter()
    baseline_predictions = baseline_model.predict(X)
    baseline_elapsed = time.perf_counter() - start

    baseline_per_ticket = baseline_elapsed / len(X)

    # DistilBERT prediction time and predictions
    start = time.perf_counter()

    distilbert_output = trainer.predict(
        TicketDataset(
            X,
            y.map(label2id),
            tokenizer
        )
    )

    distilbert_elapsed = time.perf_counter() - start

    distilbert_predictions = np.argmax(
        distilbert_output.predictions,
        axis=1
    )

    distilbert_predictions = [
        id2label[int(pred)]
        for pred in distilbert_predictions
    ]

    distilbert_per_ticket = (
        distilbert_elapsed / len(X)
    )

    # Calculate metrics
    baseline_result = evaluate_model(
        "TF-IDF + Logistic Regression",
        y,
        baseline_predictions
    )

    distilbert_result = evaluate_model(
        "Fine-tuned DistilBERT",
        y,
        distilbert_predictions
    )

    for result, training_time, inference_time in [
        (
            baseline_result,
            baseline_training_time,
            baseline_per_ticket
        ),
        (
            distilbert_result,
            distilbert_training_time,
            distilbert_per_ticket
        )
    ]:

        result["Split"] = split_name
        result["Training time (seconds)"] = training_time
        result["Inference time per ticket (seconds)"] = inference_time

        results.append(result)

    print("\nBaseline:", baseline_result)
    print("DistilBERT:", distilbert_result)


# ==================================================
# 12. COMPARISON TABLE
# ==================================================

results_df = pd.DataFrame(results)

columns = [
    "Split",
    "Model",
    "Accuracy",
    "Macro F1",
    "Training time (seconds)",
    "Inference time per ticket (seconds)"
]

results_df = results_df[columns]

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

results_path = os.path.join(
    OUTPUT_DIR,
    "distilbert_comparison_results.csv"
)

results_df.to_csv(results_path, index=False)

print("\nComparison table saved to:", results_path)

print("\nTASK COMPLETED!")
