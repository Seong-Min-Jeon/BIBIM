#!/usr/bin/env bash
# pooling_v3_text: 문구 있는 밈만으로 다시 풀링 → 판정 파일 → 확인. 기존 풀의 체크섬은 앞뒤로 비교한다.
set -euo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
PY=$R/envs/egemma/bin/python
V=$P/v3
S=$P/export/pooling_v2
D=$P/export/pooling_v3_text
cd $P
before=$(cat $S/pairs.csv $S/candidates.csv $S/queries.csv $S/judge/pairs_blind.csv $S/judge/pilot_pair_ids.txt | md5sum)
rm -rf $D
$PY -I scripts/build_pool_v3.py $D $S $V
$PY -I scripts/make_judge_files.py $D
$PY -I scripts/check_v3.py $D $S $V
after=$(cat $S/pairs.csv $S/candidates.csv $S/queries.csv $S/judge/pairs_blind.csv $S/judge/pilot_pair_ids.txt | md5sum)
[ "$before" = "$after" ] && echo "source pool unchanged: $after"
du -sh $D
