# Prepares the dataset and saves it locally

from datasets import load_dataset
import csv

# Uses the paper's test set
ds = load_dataset("wanglab/bioreason-pro-test-data", split = 'test').select_columns(['protein_id', 'organism', 'sequence'])

with open("test_set.tsv", "w", newline="") as f:
    writer = csv.DictWriter(f, 
        fieldnames=["protein_id", "organism", "sequence"],
        delimiter="\t"
    )
    writer.writeheader()
    for row in ds:
        writer.writerow({
            "protein_id": row["protein_id"],
            "organism": row["organism"],
            "sequence": row["sequence"]
        })

print(f"Saved {len(ds)} proteins to test_set.tsv")