from datasets import load_dataset
import json
import os

# Example: use the Alpaca dataset
ds = load_dataset("tatsu-lab/alpaca", split="train").train_test_split(test_size=0.1)
train_val = ds["train"].train_test_split(test_size=0.05)

def to_messages(row):
    return {
        "messages": [
            {"role": "user",    "content": row["instruction"] + ("\n" + row["input"] if row["input"] else "")},
            {"role": "assistant","content": row["output"]}
        ]
    }

data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

for dataset_split, fname in [(train_val["train"], "train.jsonl"),
                              (train_val["test"],  "valid.jsonl"),
                              (ds["test"],         "test.jsonl")]:
    filepath = os.path.join(data_dir, fname)
    with open(filepath, "w") as f:
        for row in dataset_split:
            f.write(json.dumps(to_messages(row)) + "\n")