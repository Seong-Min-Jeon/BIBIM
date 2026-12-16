"""사전 등록한 가설(기대순위.md H1~H5)을 판정 결과(Opus 주, GPT 보조)로 확인한다.
입력: <B>/results/perquery/<시스템>.npz. 없는 시스템이 들어간 비교는 "미실행"으로 둔다.
출력: <B>/results/report.json, 표준 출력(마크다운 표)
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import B, CULT  # noqa: E402

P = f"{B}/results/perquery"
R = {f[:-4]: dict(np.load(f"{P}/{f}")) for f in sorted(os.listdir(P)) if f.endswith(".npz")}
assert all(v[jn].shape == (280, len(CULT)) for v in R.values() for jn in ("gpt", "opus")), "질의별 점수의 문화권 수가 BENCH_CULTURES 와 다르다"
LABEL = {
    "random": "무작위 (풀 안)", "bm25": "BM25 (문구)", "bge_m3": "BGE-M3 (문구)", "me5_instruct": "mE5-large-instruct (문구)",
    "qwen3emb_0.6b": "Qwen3-Embedding-0.6B (문구)", "qwen3emb_4b": "Qwen3-Embedding-4B (문구)", "qwen3emb_8b": "Qwen3-Embedding-8B (문구)",
    "gemma_t": "EmbeddingGemma 2 (문구)", "qwen3vl_2b_t": "Qwen3-VL-Embedding-2B (문구)",
    "clip_l14": "CLIP ViT-L/14 (이미지)", "siglip2": "SigLIP 2 so400m (이미지)", "gemma_i": "EmbeddingGemma 2 (이미지)",
    "gemma_it": "EmbeddingGemma 2 (이미지+문구, 768)", "gemma_it_512": "EmbeddingGemma 2 (이미지+문구, 512)",
    "gemma_it_256": "EmbeddingGemma 2 (이미지+문구, 256)", "gemma_it_128": "EmbeddingGemma 2 (이미지+문구, 128)",
    "qwen3vl_2b_it": "Qwen3-VL-Embedding-2B (이미지+문구)", "qwen3vl_8b_it": "Qwen3-VL-Embedding-8B (이미지+문구)",
    "gme_2b_it": "GME-Qwen2-VL-2B (이미지+문구)", "gme_7b_it": "GME-Qwen2-VL-7B (이미지+문구)", "mme5_it": "mmE5-11B (이미지+문구)",
}
for _k, _v in list(LABEL.items()):
    LABEL[_k + "_q4"] = _v[:-1] + ", 4비트)"
# 사전 등록에 없던 추가 기준선 (결과.md 12절)
LABEL["memematch_global"] = "MemeMatch Global (문구를 가린 이미지의 BLIP 설명)"
MMTEB = {"bge_m3": 59.56, "me5_instruct": 63.22, "qwen3emb_0.6b": 64.33, "qwen3emb_4b_q4": 69.45, "qwen3emb_8b_q4": 70.58,
         "qwen3vl_2b_t": 63.87, "gemma_t": 61.36}
MMEB_IMG = {"qwen3vl_8b_it_q4": 80.1, "qwen3vl_2b_it": 75.0, "gemma_it": 57.28, "gme_7b_it_q4": 56.0, "gme_2b_it": 51.9}
rng = np.random.default_rng(0)
BOOT = [rng.integers(280, size=280) for _ in range(2000)]


def qmean(name, jn):
    return R[name][jn].mean(1)  # 질의별 6개 문화권 평균


def holm(ps):
    ps = np.asarray(ps, float)
    m, order, adj, run = len(ps), np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def compare(pairs, jn):
    """pairs: [(높을 것으로 기대한 a, b)]. 반환: 각 쌍의 차이, Holm p, 판정."""
    ok = [(a, b) for a, b in pairs if a in R and b in R]
    if not ok:
        return []
    ps = [stats.ttest_rel(qmean(a, jn), qmean(b, jn)).pvalue for a, b in ok]
    out = []
    for (a, b), p in zip(ok, holm(ps)):
        d = float((qmean(a, jn) - qmean(b, jn)).mean())
        out.append({"a": a, "b": b, "diff": d, "p_holm": float(p),
                    "verdict": ("맞음" if d > 0 else "틀림") if p < 0.05 else "구별 못 함"})
    return out


summary = {}
for n in R:
    summary[n] = {}
    for jn in ("opus", "gpt"):
        x = qmean(n, jn)
        bs = [x[b].mean() for b in BOOT]
        summary[n][jn] = {"mean": float(x.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          "culture": {cc: float(R[n][jn][:, i].mean()) for i, cc in enumerate(CULT)}}

H = {
    # 같은 정밀도(4비트)끼리 비교한다
    "H1": [("qwen3vl_8b_it_q4", "qwen3vl_2b_it_q4"), ("gme_7b_it_q4", "gme_2b_it_q4"), ("qwen3emb_4b_q4", "qwen3emb_0.6b_q4"),
           ("qwen3emb_8b_q4", "qwen3emb_4b_q4")],
    "H2": [("gemma_it", "gemma_it_512"), ("gemma_it_512", "gemma_it_256"), ("gemma_it_256", "gemma_it_128"), ("gemma_it", "gemma_it_128")],
    "H3": [(t, "bm25") for t in ("bge_m3", "me5_instruct", "qwen3emb_0.6b", "qwen3emb_4b_q4", "qwen3emb_8b_q4", "gemma_t", "qwen3vl_2b_t")],
    "H4": [("siglip2", "clip_l14")],
}
report = {"summary": summary, "tests": {}, "corr": {}}
for h, pairs in H.items():
    report["tests"][h] = {jn: compare(pairs, jn) for jn in ("opus", "gpt")}
for h, ref in (("H5a", MMTEB), ("H5b", MMEB_IMG)):
    names = [n for n in ref if n in R]
    report["corr"][h] = {"systems": names}
    for jn in ("opus", "gpt"):
        report["corr"][h][jn] = float(stats.spearmanr([ref[n] for n in names], [summary[n][jn]["mean"] for n in names]).statistic) \
            if len(names) >= 3 else None
json.dump(report, open(f"{B}/results/report.json", "w"), indent=1, ensure_ascii=False)

print("| 시스템 | Opus nDCG@5 [95% 구간] | GPT nDCG@5 [95% 구간] |\n|---|---:|---:|")
for n in sorted(R, key=lambda n: -summary[n]["opus"]["mean"]):
    o, g = summary[n]["opus"], summary[n]["gpt"]
    print(f"| {LABEL.get(n, n)} | {o['mean']:.3f} [{o['ci'][0]:.3f}, {o['ci'][1]:.3f}] | {g['mean']:.3f} [{g['ci'][0]:.3f}, {g['ci'][1]:.3f}] |")
for h in H:
    print(f"\n{h}")
    for o, g in itertools.zip_longest(report["tests"][h]["opus"], report["tests"][h]["gpt"]):
        print(f"  {o['a']} > {o['b']}: Opus {o['diff']:+.3f} (p {o['p_holm']:.3g}) {o['verdict']} | GPT {g['diff']:+.3f} (p {g['p_holm']:.3g}) {g['verdict']}")
    if not report["tests"][h]["opus"]:
        print("  미실행")
for h, c in report["corr"].items():
    print(f"\n{h} Spearman (n={len(c['systems'])}): Opus {c['opus']} GPT {c['gpt']}  {c['systems']}")
