#!/usr/bin/env bash
# OCR 문구를 넣은 RU 코퍼스만 다시 임베딩한다 (결과는 ru_ocr/emb 에 저장, 기존 emb 는 건드리지 않음). 캐시/임시 파일은 multimodal 안.
set -uo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
export HF_HOME=$R/cache/hf XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp TORCH_HOME=$R/cache/torch
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=${GPU:-1}
PY=$R/envs/gpu_st/bin/python
run() { $PY -I $P/scripts/embed_corpus.py --corpus $P/ru_ocr/corpus --emb $P/ru_ocr/emb --cultures RU "$@"; }
rm -f $P/logs/ru_done.log
( run --backend egemma --modes image,image_text,text > $P/logs/ru_egemma.log 2>&1; echo "egemma exit $?" >> $P/logs/ru_done.log ) &
( run --backend qwen2b --modes image_text,text > $P/logs/ru_qwen2b.log 2>&1; echo "qwen2b exit $?" >> $P/logs/ru_done.log ) &
wait
echo "all embedding done" >> $P/logs/ru_done.log
cat $P/logs/ru_done.log
tail -n 2 $P/logs/ru_egemma.log $P/logs/ru_qwen2b.log
