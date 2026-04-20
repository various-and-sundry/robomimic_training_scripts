#!/bin/bash
#
# Runs experiment for 100%, 95%, 90%, ... 0%
# Trains 3 models for each level
# Use different random seed each time
#
#     bash run_experiments.sh

DATASET="../datasets/can/paired/low_dim_v15.hdf5"
OUTPUT_DIR="output/"
NUM_MODELS_PER_LEVEL=3
SEEDS=(1 2 3)

# loop from 100% down to 0% in steps of 5%
for PCT in $(seq 100 -5 0); do

    echo "========================================"
    echo "  Percentage good: ${PCT}%"
    echo "========================================"

    # set the mask
    python mask.py $PCT $DATASET

    # train a few models with different seeds at this percentage
    for RUN in $(seq 1 $NUM_MODELS_PER_LEVEL); do
        SEED=${SEEDS[$((RUN - 1))]}
        echo "--- Run ${RUN}/${NUM_RUNS} (seed=${SEED}) ---"

        # train a model with a unique name
        python train.py $SEED "bc_good_${PCT}_run${RUN}" $DATASET $OUTPUT_DIR

    done
done

echo "All experiments complete!"
echo "Results saved in ${OUTPUT_DIR}"
