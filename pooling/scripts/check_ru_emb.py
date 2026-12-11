"""새 RU 임베딩을 교체 전에 확인한다: ids 순서, 문구 수, 크기, NaN, 이미지 임베딩이 기존과 같은지."""
import numpy as np

P = "/data/project/smjeon/multimodal/pooling"


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


old, new, nq = load(f"{P}/emb/egemma/RU.npz"), load(f"{P}/ru_ocr/emb/egemma/RU.npz"), load(f"{P}/ru_ocr/emb/qwen2b/RU.npz")
assert list(old["ids"]) == list(new["ids"]) == list(nq["ids"])
assert (new["has_text"] == nq["has_text"]).all()
n = int(new["has_text"].sum())
print("items", len(new["ids"]), "has_text", n)
for name, z, keys in (("egemma", new, ("image", "image_text", "text")), ("qwen2b", nq, ("image_text", "text"))):
    for k in keys:
        x = z[k].astype(np.float32)
        print(name, k, x.shape, "nan", int(np.isnan(x).sum()), "zero rows", int((np.abs(x).sum(1) == 0).sum()))
        assert len(x) == (len(new["ids"]) if k == "image" else n)
a, b = old["image"].astype(np.float32), new["image"].astype(np.float32)
a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-6)
b /= np.linalg.norm(b, axis=1, keepdims=True).clip(1e-6)
c = (a * b).sum(1)
print("egemma image old vs new cosine mean", round(float(c.mean()), 5), "min", round(float(c.min()), 5))
assert c.min() > 0.99
print("ok")
