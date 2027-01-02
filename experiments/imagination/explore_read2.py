"""Exploratory: readings compared on the kept states (no model needed)."""
import sys, glob, numpy as np, stage2 as S2
K = S2.K; n = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
def cos(X, y, Z): C = np.stack([X[y == c].mean(0) for c in range(K)]); m = C.mean(0); return (n(Z - m) @ n(C - m).T).argmax(1)
def near(X, y, Z): C = np.stack([X[y == c].mean(0) for c in range(K)]); return ((Z[:, None] - C[None]) ** 2).sum(-1).argmin(1)
res = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    d = np.load(f); y, yz = d["y"], d["yz"]; L = sorted(int(k[1:]) for k in d.files if k[0] == "X")
    z = lambda k, ls: np.concatenate([d[f"{k}{l}"] / np.sqrt((d[f"X{l}"] - d[f"X{l}"].mean(0)).var(0).mean()) for l in ls], 1)
    for nm, r in (("shrunk", S2.reader), ("cosine", cos), ("nearest", near)):
        for ls in [(l,) for l in L] + [(20, 22, 24), (16, 20, 24), tuple(L)]: res.setdefault((nm, ls), []).append((r(z("X", ls), y, z("Z", ls)) == yz).mean())
for k, v in sorted(res.items(), key=lambda t: -np.mean(t[1])): print(f"{k[0]:8s} {str(k[1]):36s} mean {np.mean(v):.3f} worst {min(v):.3f}  ", " ".join(f"{x:.2f}" for x in v))
