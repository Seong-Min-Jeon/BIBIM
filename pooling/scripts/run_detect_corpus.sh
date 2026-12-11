#!/usr/bin/env bash
# 코퍼스 전체 글자 검출. 사용: GPU=1 bash run_detect_corpus.sh <cultures> <shard i/n> <출력 csv> [최대 장수]
set -euo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
export EASYOCR_MODULE_PATH=$R/cache/easyocr XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp TORCH_HOME=$R/cache/torch
export CUDA_VISIBLE_DEVICES=${GPU:-1} OMP_NUM_THREADS=4
mkdir -p $P/v3/detect
$R/envs/ocr/bin/python -I $P/scripts/detect_corpus.py "$1" "$2" "$3" $P/text_filter/text_boxes.csv ${4:-}
