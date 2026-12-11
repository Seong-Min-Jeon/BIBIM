#!/usr/bin/env bash
# 새 RU 임베딩을 확인한 뒤 RU 입력을 교체하고, RU 풀만 새로 만들어 내보낸 풀에 끼워 넣는다.
set -euo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
PY=$R/envs/egemma/bin/python
E=$P/export/pooling_v1
A=$P/archive/ru_no_text
T=$P/ru_ocr/pool
cd $P
$PY -I scripts/check_ru_emb.py
mkdir -p $A
cp -p corpus/corpus_RU.jsonl $A/corpus_RU.jsonl
cp -p emb/egemma/RU.npz $A/egemma_RU.npz
cp -p emb/qwen2b/RU.npz $A/qwen2b_RU.npz
cp -p ru_ocr/corpus/corpus_RU.jsonl corpus/corpus_RU.jsonl
cp -p ru_ocr/emb/egemma/RU.npz emb/egemma/RU.npz
cp -p ru_ocr/emb/qwen2b/RU.npz emb/qwen2b/RU.npz
rm -rf $T
$PY -I scripts/build_pools.py $T RU
$PY -I scripts/replace_ru_pool.py $E $T $A/export
$PY -I scripts/make_judge_files.py $E
$PY -I scripts/check_ru_replace.py $E $A/export
$PY -I scripts/pool_stats_detail.py $E
du -sh $E $A
