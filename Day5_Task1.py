
import pandas as pd
from sklearn.model_selection import train_test_split

categories = {
    "Billing": [
        "I was charged twice for my subscription",
        "My invoice contains an incorrect amount",
        "I need a refund for my recent payment",
        "My payment failed but money was deducted"
    ],
    "Technical": [
        "The application crashes when I open it",
        "I receive an error while uploading files",
        "The website is loading very slowly",
        "I cannot access the application features"
    ],
    "Account": [
        "I cannot log in to my account",
        "Please help me reset my password",
        "I need to update my registered email",
        "My account has been locked unexpectedly"
    ],
    "Delivery": [
        "My order has not been delivered",
        "The shipment is delayed",
        "I received the wrong delivery",
        "Please provide an update on my order"
    ],
    "Product": [
        "The product is damaged",
        "A feature is not working as expected",
        "I received an incorrect product",
        "I need help understanding product features"
    ]
}

priorities = ["Low", "Medium", "High"]

priority_text = {
    "Low": "This issue is not urgent.",
    "Medium": "Please resolve this issue soon.",
    "High": "This issue is urgent and needs immediate attention."
}

rows = []
ticket_id = 1

for category, descriptions in categories.items():
    for priority in priorities:
        for i in range(40):
            description = descriptions[i % len(descriptions)]
            text = (
                f"Ticket {ticket_id}: {description}. "
                f"{priority_text[priority]}"
            )

            rows.append({
                "text": text,
                "category": category,
                "priority": priority
            })

            ticket_id += 1

df = pd.DataFrame(rows)

df["text"] = (
    df["text"]
    .str.lower()
    .str.strip()
)

df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

df["stratify_label"] = (
    df["category"] + "_" + df["priority"]
)

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["stratify_label"]
)

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["stratify_label"]
)

for split_df in [train_df, validation_df, test_df]:
    split_df.drop(columns=["stratify_label"], inplace=True)

df.drop(columns=["stratify_label"], inplace=True)

df.to_csv("support_tickets.csv", index=False)
train_df.to_csv("train.csv", index=False)
validation_df.to_csv("validation.csv", index=False)
test_df.to_csv("test.csv", index=False)

print("DATASET SUMMARY")
print("Total rows:", len(df))
print("\nCategory counts:")
print(df["category"].value_counts().sort_index())

print("\nPriority counts:")
print(df["priority"].value_counts().sort_index())

print("\nSPLIT SUMMARY")
for name, split_df in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Test", test_df)
]:
    print(f"\n{name}: {len(split_df)} rows")
    print("Category counts:")
    print(split_df["category"].value_counts().sort_index())
    print("Priority counts:")
    print(split_df["priority"].value_counts().sort_index())

print("\nDataset files saved successfully.")
