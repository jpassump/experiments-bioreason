#!/bin/bash

BATCH_SIZES=(32 16 8 4 2 1)

for BATCH_SIZE in "${BATCH_SIZES[@]}"; do
    echo "Running with batch size $BATCH_SIZE..."
    
    python patching_experiment.py \
        --input test_set_sampled.tsv \
        --output saving_run_results.tsv \
        --interpro_ckpt test_results_interpro_20261114_114136.json \
        --gogpt_ckpt test_results_gogpt_20261114_114136.json \
        --batch_size $BATCH_SIZE \
        --saving \
        --activation_path activations.pt \
        --resume
    
    echo "Batch size $BATCH_SIZE done."
done

echo "All done!"