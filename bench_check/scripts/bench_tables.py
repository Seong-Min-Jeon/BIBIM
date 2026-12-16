"""report.json 과 perquery 에서 결과 문서용 표를 만든다 (문화권별 표, 판정자 간 순위 일치, 4비트 영향).
사용: python -I bench_tables.py <BENCH_ROOT> > results/culture_tables.md
"""
import json
import os
import sys

import numpy as np
from scipy import stats

B = sys.argv[1]
R = json.load(open(f"{B}/results/report.json", encoding="utf-8"))
S = R["summary"]
CULT = os.environ.get("BENCH_CULTURES", "KR,IN,EG,ID,RO,RU").split(",")  # bench_common.py 와 같은 규칙
# 전체 표에 쓰는 대표 설정: 2B 이하는 원래 정밀도, 그보다 큰 모델은 4비트
MAIN = ["qwen3vl_8b_it_q4", "gme_7b_it_q4", "gme_2b_it", "gemma_it", "qwen3vl_2b_it", "siglip2", "qwen3emb_8b_q4",
        "me5_instruct", "gemma_t", "clip_l14", "bge_m3", "gemma_i", "qwen3vl_2b_t", "qwen3emb_4b_q4", "qwen3emb_0.6b",
        "bm25", "random"]
MAIN = [n for n in MAIN if n in S]
NAME = {
    "qwen3vl_8b_it_q4": "Qwen3-VL-Emb-8B 이+문 (4비트)", "gme_7b_it_q4": "GME-7B 이+문 (4비트)", "gme_2b_it": "GME-2B 이+문",
    "gemma_it": "EmbeddingGemma 2 이+문", "qwen3vl_2b_it": "Qwen3-VL-Emb-2B 이+문", "siglip2": "SigLIP 2 이미지",
    "qwen3emb_8b_q4": "Qwen3-Emb-8B 문구 (4비트)", "me5_instruct": "mE5-large-instruct 문구", "gemma_t": "EmbeddingGemma 2 문구",
    "clip_l14": "CLIP ViT-L/14 이미지", "bge_m3": "BGE-M3 문구", "gemma_i": "EmbeddingGemma 2 이미지",
    "qwen3vl_2b_t": "Qwen3-VL-Emb-2B 문구", "qwen3emb_4b_q4": "Qwen3-Emb-4B 문구 (4비트)", "qwen3emb_0.6b": "Qwen3-Emb-0.6B 문구",
    "bm25": "BM25 문구", "random": "무작위",
}
for jn in ("opus", "gpt"):
    print(f"\n### {jn}\n| 시스템 | " + " | ".join(CULT) + " | 평균 |\n|---|" + "---:|" * (len(CULT) + 1))
    order = sorted(MAIN, key=lambda n: -S[n][jn]["mean"])
    for n in order:
        c = S[n][jn]["culture"]
        best = {cc: max(S[m][jn]["culture"][cc] for m in MAIN) for cc in CULT}
        cells = [(f"**{c[cc]:.3f}**" if c[cc] == best[cc] else f"{c[cc]:.3f}") for cc in CULT]
        print(f"| {NAME[n]} | " + " | ".join(cells) + f" | {S[n][jn]['mean']:.3f} |")
    # 문화권별 순위 1위 시스템
    print("1위:", {cc: NAME[max(MAIN, key=lambda n: S[n][jn]["culture"][cc])] for cc in CULT})

sys_ = [n for n in MAIN if n != "random"]
o = [S[n]["opus"]["mean"] for n in sys_]
g = [S[n]["gpt"]["mean"] for n in sys_]
print(f"\nOpus-GPT 시스템 순위 일치 (무작위 제외 {len(sys_)}개): Kendall tau {stats.kendalltau(o, g).statistic:.3f}, "
      f"Spearman {stats.spearmanr(o, g).statistic:.3f}")
# 문화권마다 Opus 순위와 전체 Opus 순위의 일치
for cc in CULT:
    oc = [S[n]["opus"]["culture"][cc] for n in sys_]
    print(cc, f"tau(문화권 Opus, 전체 Opus) {stats.kendalltau(oc, o).statistic:.3f}")
# 4비트 영향: 같은 모델의 두 정밀도
for a, b in (("qwen3vl_2b_it", "qwen3vl_2b_it_q4"), ("gme_2b_it", "gme_2b_it_q4"), ("qwen3emb_0.6b", "qwen3emb_0.6b_q4")):
    if a in S and b in S:
        P = f"{B}/results/perquery"
        x, y = np.load(f"{P}/{a}.npz")["opus"].mean(1), np.load(f"{P}/{b}.npz")["opus"].mean(1)
        print(f"4비트 영향 {a}: Opus {S[a]['opus']['mean']:.3f} -> {S[b]['opus']['mean']:.3f} "
              f"(차이 {S[b]['opus']['mean'] - S[a]['opus']['mean']:+.3f}, p {stats.ttest_rel(x, y).pvalue:.3g}), "
              f"GPT {S[a]['gpt']['mean']:.3f} -> {S[b]['gpt']['mean']:.3f}")
