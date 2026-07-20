#!/bin/bash

TARGET_DATASETS=${TARGET_DATASETS:-"imagenetv2 imagenet_sketch imagenet_a imagenet_r"}


W_VTI=${W_VTI:-1.0}
W_CM=${W_CM:-1000}
W_SA_VALUES=${W_SA_VALUES:-${W_SA:-10.0}}
W_DIV=${W_DIV:-0.1}
MARGIN=${MARGIN:-0.01}
SA_MODE=${SA_MODE:-cosine}


if [ -n "$1" ]; then W_SA_VALUES=$1; fi
if [ -n "$2" ]; then W_DIV=$2; fi
if [ -n "$3" ]; then MARGIN=$3; fi
if [ -n "$4" ]; then TARGET_DATASETS=$4; fi
if [ -n "$5" ]; then LOAD_EPOCH=$5; fi


PYTHON=${PYTHON:-python}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="${REPO_ROOT}/Dassl.pytorch${PYTHONPATH:+:${PYTHONPATH}}"


LOAD_EPOCH=${LOAD_EPOCH:-100}


N_CTX_VISION=0
PROMPT_DEPTH_VISION=0


for W_SA in ${W_SA_VALUES}; do

OUTPUT_TAG="wvti${W_VTI}_wcm${W_CM}_wsa${W_SA}_wdiv${W_DIV}_margin${MARGIN}_samode${SA_MODE}"
EXPERIMENT_DIR="output/fgpt/cross_datasets/${OUTPUT_TAG}"
MODELPATH="${EXPERIMENT_DIR}/imagenet"
OUTPUT_DIR="${EXPERIMENT_DIR}/eval"
echo "=========================================="
echo "Testing W_SA=${W_SA}, Model Path: ${MODELPATH}"
echo "=========================================="

for TARGET_DATASET in ${TARGET_DATASETS}; do

DATAPATH=${DATAPATH:-/your/Data/path}

echo "------------------------------------------"
echo "Evaluating on ${TARGET_DATASET} (W_SA=${W_SA})"
echo "  Model Path:      ${MODELPATH}"
echo "  Load Epoch:      ${LOAD_EPOCH}"
echo "  W_VTI:            ${W_VTI}"
echo "  N_CTX_VISION:    ${N_CTX_VISION}"
echo "  Output Dir:      ${OUTPUT_DIR}/${TARGET_DATASET}"
echo "------------------------------------------"

if [ -n "${LOAD_EPOCH}" ]; then

    ${PYTHON} train.py \
        --root ${DATAPATH} \
        --seed 1 \
        --trainer FGPT \
        --dataset-config-file configs/datasets/${TARGET_DATASET}.yaml \
        --config-file configs/trainers/FGPT/cross_datasets/imagenet.yaml \
        --output-dir "${OUTPUT_DIR}/${TARGET_DATASET}" \
        --eval-only \
        --model-dir "${MODELPATH}" \
        --load-epoch ${LOAD_EPOCH} \
        TRAINER.FGPT.W_VTI ${W_VTI} \
        TRAINER.FGPT.W_CM ${W_CM} \
        TRAINER.FGPT.W_SA ${W_SA} \
        TRAINER.FGPT.W_DIV ${W_DIV} \
        TRAINER.FGPT.MARGIN ${MARGIN} \
        TRAINER.FGPT.SA_MODE ${SA_MODE} \
        TRAINER.FGPT.N_CTX_VISION ${N_CTX_VISION} \
        TRAINER.FGPT.PROMPT_DEPTH_VISION ${PROMPT_DEPTH_VISION}
else

    ${PYTHON} train.py \
        --root ${DATAPATH} \
        --seed 1 \
        --trainer FGPT \
        --dataset-config-file configs/datasets/${TARGET_DATASET}.yaml \
        --config-file configs/trainers/FGPT/cross_datasets/imagenet.yaml \
        --output-dir "${OUTPUT_DIR}/${TARGET_DATASET}" \
        --eval-only \
        --model-dir "${MODELPATH}" \
        DATASET.SUBSAMPLE_CLASSES all \
        DATASET.NUM_SHOTS -1 \
        TEST.FINAL_MODEL last_step \
        TRAINER.FGPT.W_VTI ${W_VTI} \
        TRAINER.FGPT.W_CM ${W_CM} \
        TRAINER.FGPT.W_SA ${W_SA} \
        TRAINER.FGPT.W_DIV ${W_DIV} \
        TRAINER.FGPT.MARGIN ${MARGIN} \
        TRAINER.FGPT.SA_MODE ${SA_MODE} \
        TRAINER.FGPT.N_CTX_VISION ${N_CTX_VISION} \
        TRAINER.FGPT.PROMPT_DEPTH_VISION ${PROMPT_DEPTH_VISION}
fi

echo "Evaluation on ${TARGET_DATASET} (W_SA=${W_SA}) completed!"

done

done

echo "=========================================="
echo "All evaluations completed!"
echo "  Datasets: ${TARGET_DATASETS}"
echo "=========================================="
