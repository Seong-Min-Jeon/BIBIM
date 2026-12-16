"""v2 질의 임베딩 확인: 새 질의의 id·문구 여부·크기·NaN, 그리고 기존 질의 30개를 다시 임베딩한 값이 기존 값과 같은지.
사용: python -I check_query_emb.py
"""
import json

import numpy as np

P = "/data/project/smjeon/multimodal/pooling"
V = f"{P}/v2"
MODES = {"egemma": ["image", "image_text", "text"], "qwen2b": ["image_text", "text"]}


def unit(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)


new = [json.loads(l) for l in open(f"{V}/new/corpus/queries.jsonl", encoding="utf-8")]
for b, modes in MODES.items():
    z = np.load(f"{V}/new/emb/{b}/EN.npz")
    assert list(z["ids"]) == [q["cid"] for q in new] and z["has_text"].all()
    for m in modes:
        assert z[m].shape[0] == len(new) and not np.isnan(z[m].astype(np.float32)).any(), (b, m)
    print(b, "new ok", {m: z[m].shape for m in modes})
    o, c = np.load(f"{P}/emb/{b}/EN.npz"), np.load(f"{V}/old_check/emb/{b}/EN.npz")
    where = {k: i for i, k in enumerate(o["ids"])}
    idx = [where[k] for k in c["ids"]]
    for m in modes:
        cos = (unit(o[m][idx]) * unit(c[m])).sum(1)
        assert cos.min() > 0.99, (b, m, cos.min())
        print(f"  {m}: re-embedded vs present cosine min {cos.min():.5f}")
print("ok")
