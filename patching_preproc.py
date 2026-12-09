# Simple script to sample the test set for the patching experiment and obtain the GO terms of each sampled protein as predicted by GO-GPT.
import pandas as pd
import json


ds = pd.read_csv('test_set.tsv', sep = "\t")
sample = ds.sample(frac = 0.1, random_state = 42)
sample.to_csv('test_set_sampled.tsv', sep = "\t", index = False)

sample_ids = set(sample['protein_id'])

print(f"Sampled {len(sample)} proteins from {len(ds)} total")

with open('test_results_gogpt_20261114_114136.json') as f:
    gogpt_full = json.load(f)

gogpt_sample = {k: v for k, v in gogpt_full.items() if k in sample_ids}

with open('gogpt_sample.json', 'w') as f:
    json.dump(gogpt_sample, f, indent = 4)

print(f"Filtered {len(gogpt_sample)} proteins from {len(gogpt_full)} total")