#!/bin/bash

DATASET=$1
DATAPATH=${DATAPATH:-/your/Data/path}

PYTHON=${PYTHON:-python}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="${REPO_ROOT}/Dassl.pytorch${PYTHONPATH:+:${PYTHONPATH}}"


SEED=${SEED:-1}

W_VTI=${W_VTI:-1.0}
N_CTX_VISION=${N_CTX_VISION:-0}
PROMPT_DEPTH_VISION=${PROMPT_DEPTH_VISION:-0}
W_CM=${W_CM:-1000}
W_SA=${W_SA:-10.0}
W_DIV=${W_DIV:-0.1}
MARGIN_VALUES=${MARGIN_VALUES:-${MARGIN:-0.01}}
SA_MODE=${SA_MODE:-cosine}

N_CTX_TEXT=4
CTX_INIT="a photo of a"
PREC="fp16"
PROMPT_DEPTH_TEXT=9

LR=${LR:-0.03}
BATCH_SIZE=${BATCH_SIZE:-256}
MAX_EPOCH=${MAX_EPOCH:-100}


EVAL_PERIOD=${EVAL_PERIOD:-0}
SAVE_BEST_MODEL=${SAVE_BEST_MODEL:-False}


if [ "${SAVE_BEST_MODEL}" = "True" ]; then
    FINAL_MODEL="best_val"
else
    FINAL_MODEL="last_step"
fi

TRAINER="FGPT"
if [ -n "$2" ]; then W_VTI=$2; fi
if [ -n "$3" ]; then LR=$3; fi
if [ -n "$4" ]; then BATCH_SIZE=$4; fi
if [ -n "$5" ]; then MAX_EPOCH=$5; fi
if [ -n "$6" ]; then W_SA=$6; fi
if [ -n "$7" ]; then W_DIV=$7; fi
if [ -n "$8" ]; then MARGIN_VALUES=$8; fi


for MARGIN in ${MARGIN_VALUES}; do

OUTPUT_TAG="wvti${W_VTI}_wcm${W_CM}_wsa${W_SA}_wdiv${W_DIV}_margin${MARGIN}_samode${SA_MODE}"
EXPERIMENT_DIR="output/fgpt/cross_datasets/${OUTPUT_TAG}"

echo "=========================================="
echo "Training Configuration (L_vti + Cross-Dataset):"
echo "  Dataset:         ${DATASET}"
echo "  Seed:            ${SEED}"
echo "  W_VTI:            ${W_VTI} (L_vti weight)"
echo "  N_CTX_VISION:    ${N_CTX_VISION}"
echo "  PROMPT_DEPTH_V:  ${PROMPT_DEPTH_VISION}"
echo "  W_CM:    ${W_CM}"
echo "  W_SA:        ${W_SA}"
echo "  W_DIV:          ${W_DIV}"
echo "  MARGIN:          ${MARGIN}"
echo "  SA_MODE:     ${SA_MODE}"
echo "  N_CTX_TEXT:      ${N_CTX_TEXT}"
echo "  CTX_INIT:        ${CTX_INIT}"
echo "  PROMPT_DEPTH:    ${PROMPT_DEPTH_TEXT}"
echo "  Learning Rate:   ${LR}"
echo "  Batch Size:      ${BATCH_SIZE}"
echo "  Max Epoch:       ${MAX_EPOCH}"
echo "  EVAL_PERIOD:     ${EVAL_PERIOD}"
echo "  SAVE_BEST_MODEL: ${SAVE_BEST_MODEL}"
echo "  FINAL_MODEL:     ${FINAL_MODEL}"
echo "  Output Dir:      ${EXPERIMENT_DIR}/${DATASET}"
echo "=========================================="
echo "Loss Config: L = ${W_VTI}*L_vti + L_cm + ${W_SA}*L_sa + ${W_DIV}*L_div (margin=${MARGIN}, mode=${SA_MODE})"

${PYTHON} train.py \
    --root ${DATAPATH} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/FGPT/cross_datasets/${DATASET}.yaml \
    --output-dir "${EXPERIMENT_DIR}/${DATASET}" \
    TRAINER.FGPT.W_VTI ${W_VTI} \
    TRAINER.FGPT.N_CTX_VISION ${N_CTX_VISION} \
    TRAINER.FGPT.PROMPT_DEPTH_VISION ${PROMPT_DEPTH_VISION} \
    TRAINER.FGPT.W_CM ${W_CM} \
    TRAINER.FGPT.W_SA ${W_SA} \
    TRAINER.FGPT.W_DIV ${W_DIV} \
    TRAINER.FGPT.MARGIN ${MARGIN} \
    TRAINER.FGPT.SA_MODE ${SA_MODE} \
    TRAINER.FGPT.N_CTX_TEXT ${N_CTX_TEXT} \
    TRAINER.FGPT.CTX_INIT "${CTX_INIT}" \
    TRAINER.FGPT.PROMPT_DEPTH_TEXT ${PROMPT_DEPTH_TEXT} \
    OPTIM.MAX_EPOCH ${MAX_EPOCH} \
    OPTIM.LR ${LR} \
    DATALOADER.TRAIN_X.BATCH_SIZE ${BATCH_SIZE} \
    TRAINER.FGPT.EVAL_PERIOD ${EVAL_PERIOD} \
    TRAINER.FGPT.SAVE_BEST_MODEL ${SAVE_BEST_MODEL} \
    TEST.FINAL_MODEL ${FINAL_MODEL}

echo "Cross-dataset training (L_vti) completed! Model saved to ${EXPERIMENT_DIR}/${DATASET}"

done
