#!/bin/bash

DATASET=$1

DATAPATH=${DATAPATH:-/your/Data/path}

PYTHON=${PYTHON:-python}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="${REPO_ROOT}/Dassl.pytorch${PYTHONPATH:+:${PYTHONPATH}}"

W_CM=${W_CM:-1000}
W_VTI=${W_VTI:-1.0}
N_CTX_VISION=${N_CTX_VISION:-0}
PROMPT_DEPTH_VISION=${PROMPT_DEPTH_VISION:-0}

W_SA=${W_SA:-2.0}
W_DIV=${W_DIV:-0.03}
MARGIN=${MARGIN:-0.1}
SA_MODE=${SA_MODE:-cosine}

EVAL_PERIOD=${EVAL_PERIOD:-1}
SAVE_BEST_MODEL=${SAVE_BEST_MODEL:-True}

if [ "${SAVE_BEST_MODEL}" = "True" ]; then
    FINAL_MODEL="best_val"
else
    FINAL_MODEL="last_step"
fi


OUTPUT_TAG="wvti${W_VTI}_wcm${W_CM}_wsa${W_SA}_wdiv${W_DIV}_margin${MARGIN}_samode${SA_MODE}"
EXPERIMENT_DIR="output/fgpt/base2novel/${DATASET}/${OUTPUT_TAG}"


echo "=========================================="
echo "Training FGPT on ${DATASET} base classes..."
echo "=========================================="
echo "PYTHONPATH: $PYTHONPATH"
echo "Python: ${PYTHON}"
echo "Loss Config: L = ${W_VTI}*L_vti + L_cm + ${W_SA}*L_sa + ${W_DIV}*L_div (margin=${MARGIN}, mode=${SA_MODE})"
echo "VPT Config: N_CTX_VISION=${N_CTX_VISION}, PROMPT_DEPTH_VISION=${PROMPT_DEPTH_VISION}"
echo "=========================================="
${PYTHON} train.py \
    --root ${DATAPATH} \
    --seed 1 \
    --trainer FGPT \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/FGPT/fewshot_vti/${DATASET}.yaml \
    --output-dir "${EXPERIMENT_DIR}/base" \
    DATASET.SUBSAMPLE_CLASSES base \
    TRAINER.FGPT.W_VTI ${W_VTI} \
    TRAINER.FGPT.N_CTX_VISION ${N_CTX_VISION} \
    TRAINER.FGPT.PROMPT_DEPTH_VISION ${PROMPT_DEPTH_VISION} \
    TRAINER.FGPT.W_CM ${W_CM} \
    TRAINER.FGPT.W_SA ${W_SA} \
    TRAINER.FGPT.W_DIV ${W_DIV} \
    TRAINER.FGPT.MARGIN ${MARGIN} \
    TRAINER.FGPT.SA_MODE ${SA_MODE} \
    TRAINER.FGPT.EVAL_PERIOD ${EVAL_PERIOD} \
    TRAINER.FGPT.SAVE_BEST_MODEL ${SAVE_BEST_MODEL} \
    TEST.FINAL_MODEL ${FINAL_MODEL}


echo "Evaluating FGPT on ${DATASET} novel classes..."
echo "Note: Will load model-best.pth.tar (best HM model from training phase)"
${PYTHON} train.py \
    --root ${DATAPATH} \
    --seed 1 \
    --trainer FGPT \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/FGPT/fewshot_vti/${DATASET}.yaml \
    --output-dir "${EXPERIMENT_DIR}/novel" \
    --eval-only \
    --model-dir "${EXPERIMENT_DIR}/base" \
    DATASET.SUBSAMPLE_CLASSES new \
    TRAINER.FGPT.W_VTI ${W_VTI} \
    TRAINER.FGPT.N_CTX_VISION ${N_CTX_VISION} \
    TRAINER.FGPT.PROMPT_DEPTH_VISION ${PROMPT_DEPTH_VISION} \
    TEST.FINAL_MODEL ${FINAL_MODEL}

echo "Base-to-Novel evaluation completed!"
