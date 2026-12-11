"""Build the public data files of the release (data/) from the internal build outputs.

The internal inputs are not part of the release; this script records how every released file was derived.
All six cultures of the collection are written.

Usage:
  python -I release_tools/make_release_data.py \
      --pool <pooling_v4_lang>                 pairs.csv, queries.csv, candidates.csv, build_info/
      --opus <labels_opus.jsonl> --gpt <labels_gpt.jsonl>
      --corpus-sources <corpus_sources.csv>    cid, culture, dataset, split, orig for every source meme
      --human <annotator CSV> --human <annotator CSV>   pair_id + score columns
      [--labels-csv <labels.csv>]              optional cross-check (pair_id, gpt, opus) used by the benchmark
      [--manual-dir <pooling/manual>]          folder with manual_no_text.csv
      [--with-texts]                           also write in-image texts and the annotators' translations
      --out data

By default no meme text is written: users obtain images and texts from the original datasets,
whose licenses differ (see DATA_LICENSE.md). --with-texts adds data/texts/ for redistribution
once the source licenses have been checked.
"""
import argparse
import collections
import csv
import json
import os
import re

CULTURES = ["KR", "IN", "EG", "ID", "RO", "RU"]
STRATA = ["top", "mid", "random"]
# Opus labels written before this time were carried over from earlier pool versions, which Opus judged at
# the "xhigh" reasoning-effort setting; later labels were made at "medium". GPT labeled everything at "medium".
OPUS_SPLIT = "2026-11-05T20:00"
# Some raw records (400 Opus labels, 19 GPT pilot labels) stored the judge name instead of the model ID.
MODEL_ID = {"opus": "claude-opus-5-5", "gpt": "gpt-6.1-sol"}
QUERY_SOURCE = "MemeMatch (Reddit)"
csv.field_size_limit(10**9)


def rd(path, delimiter=","):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def wr(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"  {os.path.relpath(path)}: {len(rows):,} rows")


def culture_of(cid):
    return cid.split("_", 1)[0]


def score_col(row):
    """The score column of an annotator file: 'score' or '<name>_score'."""
    cols = [c for c in row if c == "score" or c.endswith("_score")]
    assert len(cols) == 1, f"expected one score column, got {cols}"
    return cols[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--opus", required=True)
    ap.add_argument("--gpt", required=True)
    ap.add_argument("--corpus-sources", required=True)
    ap.add_argument("--human", action="append", required=True)
    ap.add_argument("--labels-csv")
    ap.add_argument("--with-texts", action="store_true")
    ap.add_argument("--manual-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pooling", "manual"),
                    help="folder with manual_no_text.csv (default: pooling/manual of this repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P, O, BI = a.pool, a.out, os.path.join(a.pool, "build_info")

    # ---- pool
    pairs = [r for r in rd(f"{P}/pairs.csv") if r["culture"] in CULTURES]
    pairs.sort(key=lambda r: (r["query_id"], CULTURES.index(r["culture"]), STRATA.index(r["kind"]),
                              int(r["best_rank"] or r["systems"].split(":")[1] or 0), r["cand_id"]))
    pid = {r["pair_id"]: r for r in pairs}
    queries = sorted(rd(f"{P}/queries.csv"), key=lambda r: r["query_id"])
    pooled = {r["cand_id"]: r for r in rd(f"{P}/candidates.csv") if r["culture"] in CULTURES}
    assert len(queries) == 280 and len({(r["query_id"], r["culture"]) for r in pairs}) == 280 * len(CULTURES)
    assert {r["cand_id"] for r in pairs} == set(pooled)

    # ---- corpus: every source meme of the six cultures with its filtering decision
    src = [r for r in rd(a.corpus_sources) if r["culture"] in CULTURES]
    keep = {r["cid"]: r for r in rd(f"{BI}/corpus_keep.csv") if r["culture"] in CULTURES}
    assert [r["cid"] for r in src] and {r["cid"] for r in src} == set(keep) and len(src) == len(keep)
    srcd = {r["cid"]: r for r in src}
    for c, r in pooled.items():  # the pool's own copy of the source identifiers must agree
        s = srcd[c]
        assert (r["dataset"], r["split"], r["orig"]) == (s["dataset"], s["split"], s["orig"]), c
        assert keep[c]["keep"] == "1", c
    print("writing", O)
    wr(f"{O}/corpus.csv", ["cand_id", "culture", "source_dataset", "source_split", "source_file", "kept", "filter_reason", "in_pool"],
       [[r["cid"], r["culture"], r["dataset"], r["split"], r["orig"], keep[r["cid"]]["keep"], keep[r["cid"]]["reason"],
         int(r["cid"] in pooled)] for r in src])

    wr(f"{O}/queries.csv", ["query_id", "intent", "sampling_round", "source_dataset", "source_file"],
       [[q["query_id"], q["intent"], q["round"], QUERY_SOURCE, q["orig_file"]] for q in queries])

    def rank_of(r):
        if r["kind"] == "top":
            return r["best_rank"]
        if r["kind"] == "mid":
            return r["systems"].split(":")[1]  # rank of the candidate in run S1
        return ""

    wr(f"{O}/pairs.csv", ["pair_id", "query_id", "culture", "cand_id", "stratum", "runs", "rank"],
       [[r["pair_id"], r["query_id"], r["culture"], r["cand_id"], r["kind"],
         r["systems"] if r["kind"] == "top" else "", rank_of(r)] for r in pairs])

    # ---- LLM judgments
    bench = {r["pair_id"]: r for r in rd(a.labels_csv)} if a.labels_csv else None
    labels = {}
    for judge, path in (("opus", a.opus), ("gpt", a.gpt)):
        recs = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["pair_id"] in pid:
                    assert d["pair_id"] not in recs, d["pair_id"]
                    recs[d["pair_id"]] = d
        assert set(recs) == set(pid), f"{judge}: {len(recs)} labels for {len(pid)} pairs"
        effort = collections.Counter()
        out = []
        for r in pairs:
            d = recs[r["pair_id"]]
            assert d["status"] == "ok" and d["score"] in (0, 1, 2, 3) and d["judge"] == judge, d["pair_id"]
            assert d["model"] in (MODEL_ID[judge], judge), d["pair_id"]
            if bench:
                assert int(bench[r["pair_id"]][judge]) == d["score"], (judge, r["pair_id"])
            e = "medium" if judge == "gpt" or d["ts"] >= OPUS_SPLIT else "xhigh"
            effort[e] += 1
            out.append({"pair_id": r["pair_id"], "query_id": r["query_id"], "culture": r["culture"], "cand_id": r["cand_id"],
                        "judge": judge, "model": MODEL_ID[judge], "reasoning_effort": e, "guideline_version": d["prompt_version"],
                        "label": d["score"], "low_confidence": d["low_confidence"], "flags": d["flags"],
                        "query_meaning": d["query_meaning"], "cand_meaning": d["cand_meaning"], "relation": d["relation"],
                        "timestamp": d["ts"]})
        os.makedirs(f"{O}/judgments", exist_ok=True)
        with open(f"{O}/judgments/{judge}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for x in out:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"  judgments/{judge}.jsonl: {len(out):,} records, effort {dict(effort)}")
        os.makedirs(f"{O}/qrels", exist_ok=True)
        with open(f"{O}/qrels/{judge}.qrels", "w", encoding="utf-8", newline="\n") as f:
            for x in out:
                f.write(f"{x['query_id']}:{x['culture']} 0 {x['cand_id']} {x['label']}\n")
        labels[judge] = {x["pair_id"]: x["label"] for x in out}
        print(f"  qrels/{judge}.qrels: label distribution {sorted(collections.Counter(labels[judge].values()).items())}")
    if bench:
        print("  labels match", a.labels_csv)

    # ---- human labels (100 English-Korean pairs, two annotators)
    ann = []
    for path in a.human:
        rows = rd(path)
        col = score_col(rows[0])
        ann.append({r["pair_id"]: int(r[col]) for r in rows})
    assert len(ann) == 2 and set(ann[0]) == set(ann[1]) and len(ann[0]) == 100 and set(ann[0]) <= set(pid)
    # annotator A is the one with more labels >= 2 (10 vs. 5), as in the paper
    ann.sort(key=lambda d: -sum(v >= 2 for v in d.values()))
    sample = {r["pair_id"]: r["sample_id"] for r in rd(a.human[0])} if "sample_id" in rd(a.human[0])[0] else {}
    hp = sorted(ann[0], key=lambda p: (sample.get(p, ""), p))
    wr(f"{O}/human/labels.csv", ["sample_id", "pair_id", "query_id", "culture", "cand_id", "stratum", "annotator_A", "annotator_B"],
       [[sample.get(p, ""), p, pid[p]["query_id"], pid[p]["culture"], pid[p]["cand_id"], pid[p]["kind"], ann[0][p], ann[1][p]] for p in hp])
    ge2 = [sum(v >= 2 for v in d.values()) for d in ann]
    exact = sum(ann[0][p] == ann[1][p] for p in hp)
    print(f"  human: labels >= 2: A {ge2[0]}, B {ge2[1]}; exact agreement {exact}/100; strata {dict(collections.Counter(pid[p]['kind'] for p in hp))}")

    # ---- filtering decisions (the six cultures only)
    F = f"{O}/filtering"

    def copy_filtered(name, src_path, cid_col="cid", delimiter=","):
        rows = rd(src_path, delimiter)
        header = list(rows[0])
        keep_rows = [r for r in rows if culture_of(r[cid_col]) in CULTURES + ["EN"] or r[cid_col].startswith("queries/")]
        wr(f"{F}/{name}", header, [[r[h] for h in header] for r in keep_rows])

    copy_filtered("lang_check.csv", f"{BI}/lang_check.csv")
    copy_filtered("presence.csv", f"{BI}/presence.csv")
    for n in ("lang_manual.csv", "presence_manual.csv", "override_manual.csv", "query_manual.csv"):
        copy_filtered(n, f"{BI}/{n}")
    qf = rd(f"{BI}/queries_final.csv")
    wr(f"{F}/query_decisions.csv", list(qf[0]), [list(r.values()) for r in qf])
    nt = rd(os.path.join(a.manual_dir, "manual_no_text.csv"))
    wr(f"{F}/no_text_manual.csv", list(nt[0]), [list(r.values()) for r in nt])
    audit = [r for r in csv.reader(open(f"{BI}/audit/audit.tsv", encoding="utf-8-sig", newline=""), delimiter="\t")
             if r and r[0] in CULTURES]
    wr(f"{F}/audit_sample.csv", ["culture", "index", "cand_id"], [r[:3] for r in audit])

    # ---- texts (only with --with-texts)
    if a.with_texts:
        T = f"{O}/texts"
        tq = [k for k in queries[0] if k.startswith("text(OCR")]
        col_ocr = next(k for k in tq if k == "text(OCR)")
        col_title = next(k for k in tq if k != "text(OCR)")
        wr(f"{T}/queries.csv", ["query_id", "text_ocr", "text_ocr_and_title"],
           [[q["query_id"], q[col_ocr], q[col_title]] for q in queries])
        wr(f"{T}/candidates.csv", ["cand_id", "text"], [[c, pooled[c]["text(OCR)"]] for c in sorted(pooled)])
        wr(f"{F}/audit_sample_texts.csv", ["culture", "index", "cand_id", "text"], audit)
    print("done")


if __name__ == "__main__":
    main()
