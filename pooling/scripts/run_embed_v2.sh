#!/usr/bin/env bash
# v2 질의를 임베딩한다. new: 새 질의 130개, old_check: 기존 질의 30개(기존 임베딩과 같은지 확인용). 기존 emb 는 건드리지 않음. 캐시/임시 파일은 multimodal 안.
set -uo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
V=$P/v2
export HF_HOME=$R/cache/hf XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp TORCH_HOME=$R/cache/torch
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=${GPU:-1}
PY=$R/envs/gpu_st/bin/python
run() { $PY -I $P/scripts/embed_corpus.py --cultures EN "$@"; }
rm -f $P/logs/v2_done.log
for d in new old_check; do
  ( run --corpus $V/$d/corpus --emb $V/$d/emb --backend egemma --modes image,image_text,text > $P/logs/v2_${d}_egemma.log 2>&1; echo "$d egemma exit $?" >> $P/logs/v2_done.log ) &
  ( run --corpus $V/$d/corpus --emb $V/$d/emb --backend qwen2b --modes image_text,text > $P/logs/v2_${d}_qwen2b.log 2>&1; echo "$d qwen2b exit $?" >> $P/logs/v2_done.log ) &
  wait
done
echo "all embedding done" >> $P/logs/v2_done.log
cat $P/logs/v2_done.log
tail -n 1 $P/logs/v2_*_egemma.log $P/logs/v2_*_qwen2b.log
