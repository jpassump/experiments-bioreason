#!/bin/bash

BATCH_SIZES=(32 16 8 4 2 1)

for layer in $(seq 2 2 35); do
    echo "Running patching experiment for layer $layer..."
    for BATCH_SIZE in "${BATCH_SIZES[@]}"; do
        echo "Running with batch size $BATCH_SIZE..."
        
        python patching_experiment.py \
            --input test_set_sampled.tsv \
            --output patching_results/patching_results_layer_${layer}.tsv \
            --interpro_ckpt test_results_interpro_20261114_114136.json \
            --gogpt_ckpt test_results_gogpt_20261114_114136.json \
            --batch_size $BATCH_SIZE \
            --patching \
            --patching_layer $layer \
            --activation_path activations.pt \
            --resume
        

        echo "Batch size $BATCH_SIZE done."
    done

    echo "Evaluating layer $layer..."
    python eval.py \
        --input patching_results/patching_results_layer_${layer}.tsv \
        --output patching_results/patching_metrics.tsv \
        --patching_layer $layer

    echo "Layer $layer done."
done

echo "All done!"