#!/usr/bin/env bash
# 질의 임베딩 확인 → 새 질의 130개의 풀 구성 → 기존 풀과 합쳐 pooling_v2 내보내기 → 판정 파일 → 확인·통계. 기존 풀의 체크섬은 앞뒤로 비교한다.
set -euo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
PY=$R/envs/egemma/bin/python
V=$P/v2
S=$P/export/pooling_v1
D=$P/export/pooling_v2
cd $P
before=$(cat $S/pairs.csv $S/candidates.csv $S/queries.csv $S/judge/pairs_blind.csv $S/judge/pilot_pair_ids.txt | md5sum)
$PY -I scripts/check_query_emb.py
rm -rf $V/new/pool
$PY -I scripts/build_pools.py $V/new/pool KR,IN,EG,ID,RO,RU $V/new
$PY -I scripts/extend_pool.py $S $V/new/pool $D $V/queries_all.jsonl
$PY -I scripts/make_judge_files.py $D
$PY -I scripts/check_v2.py $S $D
$PY -I scripts/pool_stats_detail.py $D
after=$(cat $S/pairs.csv $S/candidates.csv $S/queries.csv $S/judge/pairs_blind.csv $S/judge/pilot_pair_ids.txt | md5sum)
[ "$before" = "$after" ] && echo "source pool unchanged: $after"
du -sh $D
