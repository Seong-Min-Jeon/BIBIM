#!/usr/bin/env bash
# 로컬 PC(RTX 5060 8GB)에서 모델을 하나씩: 받기 -> 임베딩 -> 평가 -> 모델 캐시 삭제. 이미 있는 임베딩은 건너뛴다.
# 사용 (Git Bash): BENCH_ROOT=<작업 폴더> [POOL_DIR=<pooling_v4_lang 폴더>] bash run_local.sh
#   BENCH_ROOT        임베딩(emb/), 결과(results/), 로그(logs/), 모델 캐시(cache/)를 두는 폴더. Windows에서는 C:/... 꼴로 준다.
#   POOL_DIR          풀 폴더. 주지 않으면 $BENCH_ROOT/data/pooling_v4_lang
#   PY_BENCH, PY_GME  두 환경의 python. 주지 않으면 $BENCH_ROOT/envs/bench, $BENCH_ROOT/envs/gme 에서 찾는다.
set -uo pipefail
: "${BENCH_ROOT:?BENCH_ROOT(작업 폴더)를 지정한다. 예: BENCH_ROOT=D:/meme_bench bash run_local.sh}"
L="$BENCH_ROOT"
S="$(cd "$(dirname "$0")" && pwd)"
export BENCH_ROOT
export POOL_DIR="${POOL_DIR:-$BENCH_ROOT/data/pooling_v4_lang}"
export HF_HOME="$BENCH_ROOT/cache/hf" HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMP="$BENCH_ROOT/cache/tmp" TEMP="$BENCH_ROOT/cache/tmp"
mkdir -p "$L/logs" "$L/results" "$TMP"
# 환경의 python: Windows 는 Scripts/python.exe, 그 밖에는 bin/python
pyof() { if [ -x "$L/envs/$1/Scripts/python.exe" ]; then echo "$L/envs/$1/Scripts/python.exe"; else echo "$L/envs/$1/bin/python"; fi; }
PY="${PY_BENCH:-$(pyof bench)}"
PY_GME="${PY_GME:-$(pyof gme)}"
log() { echo "$(date '+%m-%d %H:%M') $*" | tee -a "$L/logs/run_local.log"; }
del() { for r in "$@"; do rm -rf "$HF_HOME/hub/models--${r//\//--}"; done; log "deleted $* (free $(df -h "$L" | tail -1 | awk '{print $4}'))"; }

# step <저장될 임베딩 이름들(쉼표)> <삭제할 저장소들(쉼표)> <스크립트> <인자...>
step() {
  local outs=$1 repos=$2; shift 2
  local need=0
  for o in ${outs//,/ }; do [ -f "$L/emb/$o.npz" ] || need=1; done
  if [ $need = 1 ]; then
    log "start $*"
    "$PY" -I -X utf8 "$S/$1" "${@:2}" >> "$L/logs/emb_${outs%%,*}.log" 2>&1
    log "end $* exit $?"
  fi
  "$PY" -I -X utf8 "$S/eval_bench.py" ${outs//,/ } >> "$L/logs/eval.log" 2>&1
  tail -n "$(echo ${outs//,/ } | wc -w)" "$L/logs/eval.log" | tee -a "$L/logs/run_local.log"
  [ -n "$repos" ] && del ${repos//,/ }
}

"$PY" -I -X utf8 "$S/eval_bench.py" random bm25 >> "$L/logs/eval.log" 2>&1; tail -n 2 "$L/logs/eval.log" | tee -a "$L/logs/run_local.log"
step bge_m3 BAAI/bge-m3 embed_bench.py bge_m3 --bs 64
step me5_instruct intfloat/multilingual-e5-large-instruct embed_bench.py me5_instruct --bs 64
step qwen3emb_0.6b "" embed_bench.py qwen3emb_0.6b --bs 64
step qwen3emb_0.6b_q4 Qwen/Qwen3-Embedding-0.6B embed_bench.py qwen3emb_0.6b --bs 64 --q4
step clip_l14 openai/clip-vit-large-patch14 embed_bench.py clip_l14 --bs 32
step siglip2 google/siglip2-so400m-patch14-224 embed_bench.py siglip2 --bs 32
step gemma_it,gemma_it_512,gemma_it_256,gemma_it_128,gemma_t,gemma_i google/embeddinggemma-2 embed_mm.py gemma --bs 8
step qwen3vl_2b_it,qwen3vl_2b_t "" embed_mm.py qwen3vl_2b --bs 4
step qwen3vl_2b_it_q4 Qwen/Qwen3-VL-Embedding-2B embed_mm.py qwen3vl_2b --bs 4 --q4
# GME 원격 코드는 transformers 4.x 용이라 별도 환경
PY="$PY_GME" step gme_2b_it "" embed_mm.py gme_2b --bs 4
PY="$PY_GME" step gme_2b_it_q4 Alibaba-NLP/gme-Qwen2-VL-2B-Instruct embed_mm.py gme_2b --bs 4 --q4
step qwen3emb_4b_q4 Qwen/Qwen3-Embedding-4B embed_bench.py qwen3emb_4b --bs 32 --q4
step qwen3emb_8b_q4 Qwen/Qwen3-Embedding-8B embed_bench.py qwen3emb_8b --bs 16 --q4
step qwen3vl_8b_it_q4 Qwen/Qwen3-VL-Embedding-8B embed_mm.py qwen3vl_8b --bs 2 --q4
PY="$PY_GME" step gme_7b_it_q4 Alibaba-NLP/gme-Qwen2-VL-7B-Instruct embed_mm.py gme_7b --bs 2 --q4
# mmE5-11B(4비트)는 8GB 에 다 올라가지 않아 공유 메모리로 넘쳐 13시간에 후보 1,100개 정도만 처리 → 제외 (11-28)
# step mme5_it_q4 intfloat/mmE5-mllama-11b-instruct embed_mm.py mme5 --q4
"$PY" -I -X utf8 "$S/bench_report.py" > "$L/results/report.md" 2>&1
log "all done"
