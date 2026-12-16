#!/usr/bin/env bash
# pooling_v4_lang: 그 문화권 언어 문구가 있는 밈만으로 다시 풀링 → 판정 파일 → 확인. 앞 풀들의 체크섬은 앞뒤로 비교한다.
set -euo pipefail
R=/data/project/smjeon/multimodal
P=$R/pooling
PY=$R/envs/egemma/bin/python
V=$P/v4
S3=$P/export/pooling_v3_text
S2=$P/export/pooling_v2
D=$P/export/pooling_v4_lang
cd $P
sum() { cat $S3/pairs.csv $S3/judge/pairs_blind.csv $S2/pairs.csv $S2/judge/pairs_blind.csv | md5sum; }
before=$(sum)
rm -rf $D
$PY -I scripts/build_pool_v4.py $D $S3 $S2 $V
$PY -I scripts/make_judge_files.py $D
$R/envs/ocr/bin/python -I scripts/check_v4.py $D $S3 $S2 $V
after=$(sum)
[ "$before" = "$after" ] && echo "source pools unchanged: $after"
du -sh $D
