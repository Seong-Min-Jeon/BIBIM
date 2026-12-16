#!/usr/bin/env bash
# 풀링용 임베딩: GPU 한 장(기본 3번)에서 EmbeddingGemma 2 와 Qwen3-VL-2B 를 동시에 돌린다. 캐시/임시 파일은 multimodal 안.
set -uo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
export HF_HOME=$R/cache/hf XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp TORCH_HOME=$R/cache/torch
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=${GPU:-3}
PY=$R/envs/gpu_st/bin/python
run() { $PY -I $P/scripts/embed_corpus.py --corpus $P/corpus --emb $P/emb "$@"; }
mkdir -p $P/logs
( run --backend egemma --modes image,image_text,text > $P/logs/egemma.log 2>&1; echo "egemma exit $?" >> $P/logs/done.log ) &
( run --backend qwen2b --modes image_text,text > $P/logs/qwen2b.log 2>&1
  $PY -I $P/scripts/embed_corpus.py --corpus $P/corpus --emb $P/emb_img --backend qwen2b --modes image --cultures EN,RU \
    > $P/logs/qwen2b_img.log 2>&1
  echo "qwen2b exit $?" >> $P/logs/done.log ) &
wait
echo "all embedding done" >> $P/logs/done.log
