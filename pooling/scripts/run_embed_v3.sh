#!/usr/bin/env bash
# v3 최종 질의 280개(OCR 문구)를 임베딩한다. 기존 emb 는 건드리지 않음. 캐시/임시 파일은 multimodal 안.
# 사용: GPU_E=1 GPU_Q=2 bash run_embed_v3.sh
set -uo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
V=$P/v3
export HF_HOME=$R/cache/hf XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp TORCH_HOME=$R/cache/torch
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=$R/envs/gpu_st/bin/python
rm -rf $V/qemb
( CUDA_VISIBLE_DEVICES=${GPU_E:-1} $PY -I $P/scripts/embed_corpus.py --cultures EN --corpus $V/qcorpus --emb $V/qemb --backend egemma --modes image,image_text,text > $P/v3/logs/qemb_egemma.log 2>&1; echo "egemma exit $?" ) &
( CUDA_VISIBLE_DEVICES=${GPU_Q:-2} $PY -I $P/scripts/embed_corpus.py --cultures EN --corpus $V/qcorpus --emb $V/qemb --backend qwen2b --modes image_text,text > $P/v3/logs/qemb_qwen2b.log 2>&1; echo "qwen2b exit $?" ) &
wait
tail -n 2 $P/v3/logs/qemb_*.log
