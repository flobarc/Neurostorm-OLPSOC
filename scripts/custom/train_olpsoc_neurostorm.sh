#!/bin/bash

set -euo pipefail

IMAGE_PATH="${IMAGE_PATH:-/workspace/data/OLPSOC_preprocessed}"
LABEL_CSV_PATH="${LABEL_CSV_PATH:-/workspace/olpsoc_all_subjects_onsets.csv}"
PROJECT_NAME="${PROJECT_NAME:-olpsoc_pain_neurostorm}"
LOAD_MODEL_PATH="${LOAD_MODEL_PATH:-}"

CMD=(
  python main.py
  --loggername tensorboard
  --project_name "${PROJECT_NAME}"
  --dataset_name OLPSOC
  --image_path "${IMAGE_PATH}"
  --label_csv_path "${LABEL_CSV_PATH}"
  --downstream_task_type classification
  --task_name pain_classification
  --num_classes 2
  --model neurostorm
  --batch_size 2
  --eval_batch_size 2
  --sequence_length 13
  --img_size 96 96 96 13
  --learning_rate 1e-4
  --num_workers 4
)

if [ -n "${LOAD_MODEL_PATH}" ]; then
  CMD+=(--load_model_path "${LOAD_MODEL_PATH}")
fi

"${CMD[@]}"
