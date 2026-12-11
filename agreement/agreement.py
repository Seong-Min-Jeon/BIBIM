"""판정자 간 일치도와 검정 (pooling_v4_lang, 점수 0~3).

비교 세 가지를 같은 지표로 계산한다.
  - LLM vs LLM     : --llm 으로 준 판정 파일끼리 (공통 pair 전부)
  - LLM vs 사람    : --human CSV 의 사람마다
  - 사람 vs 사람   : --human CSV 의 사람끼리
지표: 정확 일치율, ±1 일치율, Cohen's κ(가중 없음·선형·이차), 이진 κ(≥2, =3)와 양성 일치율, Krippendorff's α(순서·구간), 평균 점수 차.
신뢰구간: 질의(query_id) 단위 군집 부트스트랩 (같은 질의의 pair 는 서로 독립이 아니므로).
검정: Stuart–Maxwell(점수 분포가 같은가), Bowker(표가 대칭인가), Wilcoxon 부호순위(한쪽이 체계적으로 높은가),
      사람이 있으면 비열등성(LLM–사람 κ 가 사람–사람 κ 보다 0.1 넘게 낮지 않은가)과 Alternative Annotator Test.
시스템 순위: 풀의 runs 열(S1~S5 각 상위 5개 순위)로 nDCG@5, Success@5 를 판정자별로 계산하고 Kendall τ 로 비교한다.

사용 (공개본의 파일로, 저장소 루트에서):
  python -I agreement/agreement.py --pool data --llm gpt=data/judgments/gpt.jsonl --llm opus=data/judgments/opus.jsonl
         --human data/human/labels.csv --out <폴더> [--split opus=2026-11-05T20:00] [--boot 2000] [--seed 0]
  --pool  : pairs.csv 가 있는 폴더.
  --split 이름=시각 : 그 판정자의 기록을 기록 시각 기준으로 둘로 나눠(이전/이후) 따로도 비교한다.

읽는 형식은 두 가지다. 공개본의 형식과, 만들 때 쓴 작업 파일의 형식을 모두 읽는다.
  pairs.csv : 층은 stratum 열(작업 파일은 kind), 풀링 run 순위는 runs 열(작업 파일은 systems).
  판정 JSONL: 점수는 label, 시각은 timestamp (작업 파일은 status 가 ok 인 줄의 score, ts).
  사람 CSV  : pair_id 열과 annotator_<이름> 열들 (작업 파일은 <이름>_score 열들).
"""
import argparse
import collections
import csv
import itertools
import json
import os
import warnings

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)  # 부트스트랩 표본에 3점이 하나도 없을 때 등의 nan 경고
K = 4
IDX = np.arange(K)
DIST = np.abs(IDX[:, None] - IDX[None, :]).astype(float)
SYSTEMS = ["S1", "S2", "S3", "S4", "S5"]
CULTURES = ["KR", "IN", "EG", "ID", "RO", "RU"]


# ---------- 읽기 ----------
def col(row, *names):
    """row 에 있는 첫 번째 열 이름을 고른다 (공개본 이름, 작업 파일 이름 순서로 준다)."""
    for n in names:
        if n in row:
            return n
    raise SystemExit(f"열이 없습니다: {' 또는 '.join(names)} (있는 열: {', '.join(row)})")


def load_llm(path):
    """판정 JSONL. 공개본: label, timestamp. 작업 파일: status 가 ok 인 줄의 score, ts."""
    score, ts = {}, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "label" in r:
                v, t = r["label"], r.get("timestamp", "")
            elif r.get("status") == "ok":
                v, t = r.get("score"), r.get("ts", "")
            else:
                continue
            if isinstance(v, str) and v.strip() in ("0", "1", "2", "3"):
                v = int(v)
            if v in (0, 1, 2, 3) and not isinstance(v, bool):
                score[r["pair_id"]] = int(v)
                ts[r["pair_id"]] = t or ""
    return score, ts


def load_human(path):
    """사람 CSV. 공개본: annotator_<이름> 열. 작업 파일: <이름>_score 열."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {c: c[len("annotator_"):] for c in rows[0] if c.startswith("annotator_") and len(c) > len("annotator_")}
    names.update({c: c[: -len("_score")] for c in rows[0] if c.endswith("_score") and len(c) > len("_score")})
    if not names:
        raise SystemExit(f"사람 점수 열이 없습니다: annotator_<이름> 또는 <이름>_score (있는 열: {', '.join(rows[0])})")
    return {name: {r["pair_id"]: int(r[c]) for r in rows if r[c].strip() != ""} for c, name in names.items()}


# ---------- 표에서 계산하는 지표 ----------
def kappa_w(P, W):
    E = np.outer(P.sum(1), P.sum(0))
    den = (W * E).sum()
    return 1 - (W * P).sum() / den if den > 0 else np.nan


def metrics(T):
    T = np.asarray(T, float)
    n = T.sum()
    if n == 0:
        return None
    P = T / n
    pa, pb = P.sum(1), P.sum(0)
    m = {"n": int(round(n)), "exact": np.trace(P), "within1": P[DIST <= 1].sum(),
         "mean_a": (pa * IDX).sum(), "mean_b": (pb * IDX).sum()}
    m["mean_diff"] = m["mean_a"] - m["mean_b"]
    m["kappa"] = kappa_w(P, (DIST > 0).astype(float))
    m["kappa_linear"] = kappa_w(P, DIST)
    m["kappa_quadratic"] = kappa_w(P, DIST ** 2)
    for name, thr in (("bin2", 2), ("bin3", 3)):
        pos = IDX >= thr
        a11, a00 = P[np.ix_(pos, pos)].sum(), P[np.ix_(~pos, ~pos)].sum()
        a10, a01 = P[np.ix_(pos, ~pos)].sum(), P[np.ix_(~pos, pos)].sum()
        pA, pB = a11 + a10, a11 + a01
        pe = pA * pB + (1 - pA) * (1 - pB)
        m[f"kappa_{name}"] = (a11 + a00 - pe) / (1 - pe) if pe < 1 else np.nan
        den = 2 * a11 + a10 + a01
        m[f"pos_agree_{name}"] = 2 * a11 / den if den > 0 else np.nan
        m[f"prev_a_{name}"], m[f"prev_b_{name}"] = pA, pB
    # Krippendorff's α (평가자 2명, 빠진 값 없음): 일치 행렬 O = T + Tᵀ
    O = T + T.T
    nc, N2 = O.sum(1), O.sum()
    for name in ("ordinal", "interval"):
        if name == "interval":
            d2 = DIST ** 2
        else:
            d2 = np.array([[(nc[min(c, k): max(c, k) + 1].sum() - (nc[c] + nc[k]) / 2) ** 2 for k in range(K)] for c in range(K)])
        De = (np.outer(nc, nc) * d2).sum()
        m[f"alpha_{name}"] = 1 - (N2 - 1) * (O * d2).sum() / De if De > 0 else np.nan
    return m


def stuart_maxwell(T):
    T = np.asarray(T, float)
    d = (T.sum(1) - T.sum(0))[:-1]
    S = -(T + T.T)[:-1, :-1]
    np.fill_diagonal(S, (T.sum(1) + T.sum(0) - 2 * np.diag(T))[:-1])
    df = np.linalg.matrix_rank(S)
    if df == 0:
        return np.nan, 0, np.nan
    stat = float(d @ np.linalg.pinv(S) @ d)
    return stat, int(df), float(stats.chi2.sf(stat, df))


def bowker(T):
    T = np.asarray(T, float)
    stat, df = 0.0, 0
    for i in range(K):
        for j in range(i + 1, K):
            s = T[i, j] + T[j, i]
            if s > 0:
                stat += (T[i, j] - T[j, i]) ** 2 / s
                df += 1
    return stat, df, float(stats.chi2.sf(stat, df)) if df else np.nan


# ---------- 군집 부트스트랩 ----------
def per_query_tables(a, b, items, qof):
    qs = sorted({qof[i] for i in items})
    qi = {q: k for k, q in enumerate(qs)}
    Tq = np.zeros((len(qs), K, K))
    for i in items:
        Tq[qi[qof[i]], a[i], b[i]] += 1
    return Tq


def boot_weights(nq, B, rng):
    return np.stack([np.bincount(rng.integers(nq, size=nq), minlength=nq) for _ in range(B)]).astype(float)


KEYS = ["exact", "within1", "mean_diff", "kappa", "kappa_linear", "kappa_quadratic", "kappa_bin2", "pos_agree_bin2",
        "kappa_bin3", "alpha_ordinal", "alpha_interval"]


def compare(a, b, items, qof, B, rng):
    Tq = per_query_tables(a, b, items, qof)
    T = Tq.sum(0)
    m = metrics(T)
    W = boot_weights(len(Tq), B, rng)
    boots = [metrics(np.einsum("q,qij->ij", w, Tq)) for w in W]
    ci = {k: (float(np.nanpercentile([x[k] for x in boots], 2.5)), float(np.nanpercentile([x[k] for x in boots], 97.5))) for k in KEYS}
    diffs = np.array([a[i] - b[i] for i in items])
    nz = diffs[diffs != 0]
    wil = stats.wilcoxon(nz) if len(nz) > 0 else None
    return {"metrics": m, "ci": ci, "table": T.astype(int).tolist(), "n_queries": len(Tq),
            "stuart_maxwell": stuart_maxwell(T), "bowker": bowker(T),
            "wilcoxon_p": float(wil.pvalue) if wil is not None else np.nan,
            "n_diff_ge2": int((np.abs(diffs) >= 2).sum()), "boot_kq": [x["kappa_quadratic"] for x in boots], "Tq": Tq}


# ---------- 시스템 순위 ----------
def system_eval(pairs, raters):
    block_pairs = collections.defaultdict(list)
    runs = collections.defaultdict(dict)
    runs_col = col(pairs[0], "runs", "systems")
    for r in pairs:
        key = (r["query_id"], r["culture"])
        block_pairs[key].append(r["pair_id"])
        for tok in filter(None, r[runs_col].split(";")):
            s, rk = tok.split(":")
            runs[key + (s,)][int(rk)] = r["pair_id"]
    queries = sorted({q for q, _ in block_pairs})
    # 작업 파일의 systems 열에는 MID:<S1 순위>, RANDOM:0 표시도 있다. 평가는 S1~S5 만 한다.
    bad = [(q, cc, s) for q, cc in block_pairs for s in SYSTEMS if sorted(runs.get((q, cc, s), {})) != [1, 2, 3, 4, 5]]
    disc = 1 / np.log2(np.arange(2, 7))
    out = {}
    for name, sc in raters.items():
        nd = np.full((len(queries), len(CULTURES), len(SYSTEMS)), np.nan)
        su = np.full_like(nd, np.nan)
        for qi, q in enumerate(queries):
            for ci, cc in enumerate(CULTURES):
                ideal = sorted((sc[p] for p in block_pairs[(q, cc)]), reverse=True)[:5]
                idcg = float((np.array(ideal + [0] * (5 - len(ideal))) * disc).sum())
                for si, s in enumerate(SYSTEMS):
                    rel = np.array([sc[runs[(q, cc, s)][k]] for k in range(1, 6)])
                    nd[qi, ci, si] = (rel * disc).sum() / idcg if idcg > 0 else 0.0
                    su[qi, ci, si] = float((rel >= 2).any())
        out[name] = {"ndcg": nd, "success": su}
    return out, queries, bad


def tau(x, y):
    t = stats.kendalltau(x, y)
    return float(t.statistic), float(t.pvalue)


def system_agreement(ev, A, Bn, B, rng):
    res = {}
    for metric in ("ndcg", "success"):
        xa, xb = ev[A][metric], ev[Bn][metric]
        nq = xa.shape[0]
        sys_a, sys_b = xa.mean((0, 1)), xb.mean((0, 1))
        run_a, run_b = xa.mean(0).ravel(), xb.mean(0).ravel()
        boots5, boots30 = [], []
        for _ in range(B):
            idx = rng.integers(nq, size=nq)
            boots5.append(tau(xa[idx].mean((0, 1)), xb[idx].mean((0, 1)))[0])
            boots30.append(tau(xa[idx].mean(0).ravel(), xb[idx].mean(0).ravel())[0])
        res[metric] = {"sys_a": sys_a.tolist(), "sys_b": sys_b.tolist(),
                       "tau5": tau(sys_a, sys_b), "tau5_ci": (float(np.nanpercentile(boots5, 2.5)), float(np.nanpercentile(boots5, 97.5))),
                       "tau30": tau(run_a, run_b), "tau30_ci": (float(np.nanpercentile(boots30, 2.5)), float(np.nanpercentile(boots30, 97.5))),
                       "per_culture_tau": {cc: tau(xa.mean(0)[ci], xb.mean(0)[ci])[0] for ci, cc in enumerate(CULTURES)}}
    # 시스템 쌍별 유의성 결론이 같은가 (질의별 평균 nDCG@5, 대응 t 검정, Holm 보정)
    concl = {}
    for name in (A, Bn):
        xq = ev[name]["ndcg"].mean(1)  # (query, system)
        ps, signs, prs = [], [], []
        for i, j in itertools.combinations(range(len(SYSTEMS)), 2):
            t = stats.ttest_rel(xq[:, i], xq[:, j])
            ps.append(t.pvalue); signs.append(np.sign(t.statistic)); prs.append(f"{SYSTEMS[i]}-{SYSTEMS[j]}")
        rej = multipletests(ps, method="holm")[0]
        concl[name] = {pr: (int(s) if r else 0) for pr, s, r in zip(prs, signs, rej)}
    same = sum(concl[A][k] == concl[Bn][k] for k in concl[A])
    res["pairwise_conclusions"] = {"by_rater": concl, "same": same, "total": len(concl[A])}
    return res


# ---------- 사람과의 비교 ----------
def alt_test(humans, llm, eps, alpha=0.05):
    """Calderon et al. (2025) Alternative Annotator Test. 정렬 점수 S = -(나머지 사람들과의 평균 절대 점수 차).

    Benjamini–Yekutieli 보정은 이 LLM 하나의 사람별 검정(사람 수 m개)에 건다. 다른 LLM의 검정과 묶지 않는다.
    by_threshold 는 p 가 작은 순서로 i 번째인 검정의 임계값 alpha·i / (m·(1 + 1/2 + … + 1/m)) 이다.
    """
    rows, ps = [], []
    for j in humans:
        others = [h for h in humans if h != j]
        items = [i for i in humans[j] if i in llm and any(i in humans[h] for h in others)]
        wf, wh = [], []
        for i in items:
            vals = [humans[h][i] for h in others if i in humans[h]]
            sf = -np.mean([abs(llm[i] - v) for v in vals])
            sh = -np.mean([abs(humans[j][i] - v) for v in vals])
            wf.append(float(sf >= sh)); wh.append(float(sh >= sf))
        d = np.array(wf) - np.array(wh) + eps
        if len(d) < 2:
            p = np.nan
        elif np.allclose(d, d[0]):
            p = 0.0 if d[0] > 0 else 1.0
        else:
            p = float(stats.ttest_1samp(d, 0, alternative="greater").pvalue)
        rows.append({"excluded": j, "n": len(items), "rho_llm": float(np.mean(wf)) if wf else np.nan,
                     "rho_human": float(np.mean(wh)) if wh else np.nan, "p": p})
        ps.append(p)
    valid = [k for k, p in enumerate(ps) if not np.isnan(p)]
    if valid:
        rej = multipletests([ps[k] for k in valid], alpha=alpha, method="fdr_by")[0]
        m = len(valid)
        cm = sum(1 / i for i in range(1, m + 1))
        rank = {k: i for i, k in enumerate(sorted(valid, key=lambda k: ps[k]), 1)}
        for k, r in zip(valid, rej):
            rows[k]["reject"] = bool(r)
            rows[k]["by_threshold"] = alpha * rank[k] / (m * cm)
    omega = np.mean([r.get("reject", False) for r in rows]) if rows else np.nan
    return {"eps": eps, "rows": rows, "winning_rate": float(omega), "passed": bool(omega >= 0.5),
            "avg_adv_prob": float(np.nanmean([r["rho_llm"] for r in rows])) if rows else np.nan}


# ---------- 출력 ----------
def f3(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci3(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def comp_rows(label, r):
    m, c = r["metrics"], r["ci"]
    return (f"| {label} | {m['n']:,} | {f3(m['exact'])} {ci3(c['exact'])} | {f3(m['within1'])} {ci3(c['within1'])} | "
            f"{f3(m['kappa_quadratic'])} {ci3(c['kappa_quadratic'])} | {f3(m['kappa_bin2'])} {ci3(c['kappa_bin2'])} | "
            f"{f3(m['alpha_ordinal'])} {ci3(c['alpha_ordinal'])} | {m['mean_diff']:+.3f} {ci3(c['mean_diff'])} |")


HEAD = ("| 비교 | n | 정확 일치 | ±1 일치 | 이차 가중 κ | 이진 κ (≥2) | α (순서) | 평균 차 (A−B) |\n"
        "|---|---:|---|---|---|---|---|---|")


def main():
    global CULTURES
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--llm", action="append", required=True)
    ap.add_argument("--human")
    ap.add_argument("--split", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cultures", default=",".join(CULTURES), help="이 문화권의 쌍만 쓴다 (쉼표 목록, 기본은 여섯 문화권 전부)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    CULTURES = args.cultures.split(",")

    with open(os.path.join(args.pool, "pairs.csv"), encoding="utf-8-sig", newline="") as f:
        pairs = [r for r in csv.DictReader(f) if r["culture"] in CULTURES]
    qof = {r["pair_id"]: r["query_id"] for r in pairs}
    cof = {r["pair_id"]: r["culture"] for r in pairs}
    stratum_col = col(pairs[0], "stratum", "kind")
    kof = {r["pair_id"]: r[stratum_col] for r in pairs}
    llm, llm_ts = {}, {}
    for spec in args.llm:
        name, path = spec.split("=", 1)
        llm[name], llm_ts[name] = load_llm(path)
        llm[name] = {p: s for p, s in llm[name].items() if p in qof}
    humans = load_human(args.human) if args.human else {}
    humans = {h: {p: s for p, s in d.items() if p in qof} for h, d in humans.items()}

    md = ["# 판정자 간 일치도와 검정", "",
          f"- 풀: `pooling_v4_lang` ({len(pairs):,} pair, 문화권 {', '.join(CULTURES)}). 점수 0~3. 신뢰구간은 질의 단위 군집 부트스트랩 {args.boot}회의 2.5~97.5 백분위.",
          "- 평균 차는 (앞 판정자 − 뒤 판정자)의 점수 평균 차이다.", ""]
    res_json = {}

    # 점수 분포
    md += ["## 1. 점수 분포", "", "| 판정자 | n | 0 | 1 | 2 | 3 | 평균 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, d in list(llm.items()) + list(humans.items()):
        c = collections.Counter(d.values())
        n = len(d)
        md.append(f"| {name} | {n:,} | " + " | ".join(f"{c[k]:,} ({c[k] / n:.1%})" for k in range(K)) + f" | {np.mean(list(d.values())):.3f} |")
    md.append("")

    # LLM vs LLM
    names = list(llm)
    md += ["## 2. LLM vs LLM", "", HEAD]
    llm_pairs = {}
    for A, Bn in itertools.combinations(names, 2):
        items = sorted(set(llm[A]) & set(llm[Bn]))
        r = compare(llm[A], llm[Bn], items, qof, args.boot, rng)
        llm_pairs[(A, Bn)] = (items, r)
        md.append(comp_rows(f"{A} vs {Bn}", r))
    md.append("")
    for (A, Bn), (items, r) in llm_pairs.items():
        m, T = r["metrics"], r["table"]
        md += [f"### {A} vs {Bn}", "", f"교차표 (행 {A}, 열 {Bn})", "", "| | 0 | 1 | 2 | 3 |", "|---|---:|---:|---:|---:|"]
        md += [f"| **{i}** | " + " | ".join(f"{v:,}" for v in T[i]) + " |" for i in range(K)]
        sm, bw = r["stuart_maxwell"], r["bowker"]
        md += ["",
               f"- 가중 없는 κ {f3(m['kappa'])} {ci3(r['ci']['kappa'])}, 선형 가중 κ {f3(m['kappa_linear'])} {ci3(r['ci']['kappa_linear'])}, α(구간) {f3(m['alpha_interval'])} {ci3(r['ci']['alpha_interval'])}",
               f"- 이진(≥2): 양성 비율 {A} {m['prev_a_bin2']:.2%}, {Bn} {m['prev_b_bin2']:.2%}. 양성 일치율 {f3(m['pos_agree_bin2'])} {ci3(r['ci']['pos_agree_bin2'])}",
               f"- 엄격 이진(=3) κ {f3(m['kappa_bin3'])} {ci3(r['ci']['kappa_bin3'])}",
               f"- Stuart–Maxwell (주변 분포가 같은가): χ²={sm[0]:.1f}, df={sm[1]}, p={sm[2]:.3g}",
               f"- Bowker (대칭인가): χ²={bw[0]:.1f}, df={bw[1]}, p={bw[2]:.3g}",
               f"- Wilcoxon 부호순위 (한쪽이 체계적으로 높은가): p={r['wilcoxon_p']:.3g}. 평균 차 {m['mean_diff']:+.3f} {ci3(r['ci']['mean_diff'])}",
               f"- 2점 이상 차이(재판정 대상): {r['n_diff_ge2']:,}쌍 ({r['n_diff_ge2'] / m['n']:.2%})", ""]
        # 나눠 보기
        groups = [("문화권", {cc: [i for i in items if cof[i] == cc] for cc in CULTURES}),
                  ("층", {k: [i for i in items if kof[i] == k] for k in ("top", "mid", "random")})]
        for spec in args.split:
            nm, t0 = spec.split("=", 1)
            if nm in (A, Bn):
                groups.append((f"{nm} 기록 시각", {f"{t0} 이전": [i for i in items if llm_ts[nm][i] < t0],
                                                f"{t0} 이후": [i for i in items if llm_ts[nm][i] >= t0]}))
        for gname, sub in groups:
            md += [f"{gname}별", "", HEAD]
            for lab, its in sub.items():
                if its:
                    md.append(comp_rows(lab, compare(llm[A], llm[Bn], its, qof, args.boot, rng)))
            md.append("")
        res_json[f"{A}_vs_{Bn}"] = {k: v for k, v in r.items() if k not in ("boot_kq", "Tq")}

    # 시스템 순위
    ev, queries, bad = system_eval(pairs, llm)
    md += ["## 3. 시스템 순위 일치 (LLM vs LLM)", "",
           f"- S1~S5 각 상위 5개(풀의 runs 열)로 블록마다 nDCG@5(이득 = 점수 0~3, 이상적 순위는 그 블록의 판정된 pair 전체)와 Success@5(상위 5개 중 2점 이상이 있으면 1)를 구했다. 블록 {len(queries) * len(CULTURES):,}개, 순위가 1~5로 다 차지 않은 run: {len(bad)}개.",
           f"- τ5: 시스템 5개의 전체 평균 순위. τ30: 시스템×문화권 {len(SYSTEMS) * len(CULTURES)}개 run의 순위. 신뢰구간은 질의 부트스트랩.", ""]
    for A, Bn in itertools.combinations(names, 2):
        sa = system_agreement(ev, A, Bn, args.boot, rng)
        md += [f"### {A} vs {Bn}", "", "| 시스템 | " + " | ".join(f"nDCG@5 ({x})" for x in (A, Bn)) + " | " + " | ".join(f"Success@5 ({x})" for x in (A, Bn)) + " |",
               "|---|---:|---:|---:|---:|"]
        for si, s in enumerate(SYSTEMS):
            md.append(f"| {s} | {sa['ndcg']['sys_a'][si]:.4f} | {sa['ndcg']['sys_b'][si]:.4f} | {sa['success']['sys_a'][si]:.4f} | {sa['success']['sys_b'][si]:.4f} |")
        md.append("")
        for metric, lab in (("ndcg", "nDCG@5"), ("success", "Success@5")):
            x = sa[metric]
            md.append(f"- {lab}: τ5 = {x['tau5'][0]:.3f} (p={x['tau5'][1]:.3g}) {ci3(x['tau5_ci'])}, τ30 = {x['tau30'][0]:.3f} (p={x['tau30'][1]:.3g}) {ci3(x['tau30_ci'])}. "
                      "문화권별 τ(5개 시스템): " + ", ".join(f"{cc} {v:.2f}" for cc, v in x["per_culture_tau"].items()))
        pc = sa["pairwise_conclusions"]
        md += [f"- 시스템 쌍 10개의 유의성 결론(nDCG@5, 질의별 대응 t 검정, Holm 보정, 5%)이 같은 쌍: {pc['same']}/{pc['total']}",
               "  - " + "; ".join(f"{k}: {pc['by_rater'][A][k]:+d}/{pc['by_rater'][Bn][k]:+d}" for k in pc["by_rater"][A]) +
               f"  (+1 앞 시스템이 유의하게 높음, -1 낮음, 0 유의하지 않음; {A}/{Bn})", ""]
        res_json[f"system_{A}_vs_{Bn}"] = sa

    # 사람
    if humans:
        hn = list(humans)
        md += ["## 4. LLM vs 사람", "", HEAD]
        for L in names:
            for h in hn:
                items = sorted(set(llm[L]) & set(humans[h]))
                if items:
                    md.append(comp_rows(f"{L} vs {h}", compare(llm[L], humans[h], items, qof, args.boot, rng)))
        md += ["", "## 5. 사람 vs 사람", "", HEAD]
        hh = {}
        for a, b in itertools.combinations(hn, 2):
            items = sorted(set(humans[a]) & set(humans[b]))
            if items:
                hh[(a, b)] = compare(humans[a], humans[b], items, qof, args.boot, rng)
                md.append(comp_rows(f"{a} vs {b}", hh[(a, b)]))
        md.append("")
        if len(hn) >= 2:
            md += ["## 6. LLM이 사람을 대신할 수 있는가", "",
                   "### 6.1 비열등성: κ_q(LLM, 사람 k) − κ_q(사람 j, 사람 k) > −0.1 인가", "",
                   "| LLM | 기준 사람 k | 비교 사람 j | n | κ(LLM,k) | κ(j,k) | 차 | 95% CI | 단측 5% 하한 | 판정 |", "|---|---|---|---:|---:|---:|---:|---|---:|---|"]
            for L in names:
                for k, j in itertools.permutations(hn, 2):
                    items = sorted(set(llm[L]) & set(humans[k]) & set(humans[j]))
                    if len(items) < 2:
                        continue
                    Tl = per_query_tables(llm[L], humans[k], items, qof)
                    Th = per_query_tables(humans[j], humans[k], items, qof)
                    W = boot_weights(len(Tl), args.boot, rng)
                    dl = [metrics(np.einsum("q,qij->ij", w, Tl))["kappa_quadratic"] - metrics(np.einsum("q,qij->ij", w, Th))["kappa_quadratic"] for w in W]
                    kl, kh = metrics(Tl.sum(0))["kappa_quadratic"], metrics(Th.sum(0))["kappa_quadratic"]
                    lo5 = float(np.nanpercentile(dl, 5))
                    md.append(f"| {L} | {k} | {j} | {len(items)} | {kl:.3f} | {kh:.3f} | {kl - kh:+.3f} | [{np.nanpercentile(dl, 2.5):+.3f}, {np.nanpercentile(dl, 97.5):+.3f}] | {lo5:+.3f} | {'비열등' if lo5 > -0.1 else '입증 못 함'} |")
            md += ["", "### 6.2 Alternative Annotator Test (Calderon et al., 2025)", "",
                   "사람을 한 명씩 빼고, 남은 사람들과 LLM이 더 가까운지 뺀 사람이 더 가까운지 문항마다 비교한다(정렬 점수 = −평균 절대 점수 차). "
                   "H0: ρ_LLM − ρ_사람 ≤ −ε 를 단측 t 검정한다. Benjamini–Yekutieli 보정(5%)은 LLM마다 따로, 그 LLM의 사람별 검정(사람 수 m개)에 건다. "
                   "임계값은 p가 작은 순서로 i번째인 검정에 0.05·i / (m·(1 + 1/2 + … + 1/m))이다. 승률 ω(기각된 사람 비율)가 0.5 이상이면 통과.", "",
                   "| LLM | ε | 승률 ω | 통과 | 평균 ρ_LLM | 사람별 (n, ρ_LLM, ρ_사람, p, 임계값, 기각) |", "|---|---:|---:|---|---:|---|"]
            for L in names:
                for eps in (0.1, 0.15, 0.2):
                    at = alt_test(humans, llm[L], eps)
                    md.append(f"| {L} | {eps} | {at['winning_rate']:.2f} | {'예' if at['passed'] else '아니오'} | {at['avg_adv_prob']:.3f} | " +
                              "; ".join(f"{r['excluded']} ({r['n']}, {r['rho_llm']:.2f}, {r['rho_human']:.2f}, {r['p']:.3g}, "
                                        f"{r['by_threshold']:.4f}, {'예' if r['reject'] else '아니오'})" if "by_threshold" in r else
                                        f"{r['excluded']} ({r['n']}, {r['rho_llm']:.2f}, {r['rho_human']:.2f}, {r['p']:.3g}, –, –)"
                                        for r in at["rows"]) + " |")
            md += ["", "- 사람이 2명이면 각 사람을 뺀 비교가 '남은 1명'과의 비교라서 검정력이 약하다. 원 논문은 3명 이상, 문항 30개 이상(보통 50~100개)을 권한다.", ""]

    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res_json, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", os.path.join(args.out, "results.md"))


if __name__ == "__main__":
    main()
