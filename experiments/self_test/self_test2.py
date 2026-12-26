"""Try-out for step 66: order puzzles where the answer can be yes, no or can't tell. For any reader.

    python experiments/self_test/self_test2.py make SEED SIZES PER_KIND OUT     prints puzzles, hides the key in OUT.key.json
    python experiments/self_test/self_test2.py score OUT.key.json ANSWERS...    answers: y, n or c, separated by spaces

Yes and no never rest on one stated premise: at least two must be joined. The key is checked by reachability.
"""
import hashlib, json, random, sys

THINGS = "cup fork lamp book clock vase phone candle bowl key pen mug plate radio shell coin".split()


def reach(n, prem):
    R = [[False] * n for _ in range(n)]
    for a, b in prem:
        R[a][b] = True
    for k in range(n):
        for i in range(n):
            for j in range(n):
                R[i][j] = R[i][j] or (R[i][k] and R[k][j])
    return R


def puzzle(rng, n, kind):
    while True:
        o = rng.sample(range(n), n)
        prem = {(o[i], o[rng.choice([j for j in range(i + 1, min(n, i + 4))])]) for i in range(n - 1)}   # everything is tied to something
        while len(prem) < n:
            i, j = sorted(rng.sample(range(n), 2))
            prem.add((o[i], o[j]))
        R = reach(n, prem)
        pairs = [(a, b) for a in range(n) for b in range(n) if a != b and (a, b) not in prem and (b, a) not in prem
                 and {"y": R[a][b], "n": R[b][a], "c": not R[a][b] and not R[b][a]}[kind]]
        if pairs:
            break
    a, b = rng.choice(pairs)
    names, prem = rng.sample(THINGS, n), sorted(prem)
    rng.shuffle(prem)
    text = " ".join(f"The {names[x]} is left of the {names[y]}." if rng.random() < .5 else f"The {names[y]} is right of the {names[x]}." for x, y in prem)
    return text + f" Is the {names[a]} left of the {names[b]}?"


def make(seed, sizes, per, out):
    rng = random.Random(int(seed))
    items = [(int(n), k, puzzle(rng, int(n), k)) for n in sizes.split(",") for k in "ync" for _ in range(int(per))]
    rng.shuffle(items)
    key = json.dumps([dict(n=n, key=k, text=t) for n, k, t in items])
    open(out + ".key.json", "w").write(key)
    print("key sha256", hashlib.sha256(key.encode()).hexdigest()[:16])
    for i, (_, _, t) in enumerate(items, 1):
        print(f"{i}. {t}")


def score(f, *files):
    K = json.load(open(f))
    for g in files:
        a = open(g).read().split()
        assert len(a) == len(K)
        print(g, f"all {sum(x == k['key'] for x, k in zip(a, K))}/{len(K)}")
        for n in sorted({k["n"] for k in K}):
            print(f"  {n:2d} things: " + ", ".join(f"{name} {sum(x == k['key'] for x, k in zip(a, K) if k['n'] == n and k['key'] == q)}/{sum(k['n'] == n and k['key'] == q for k in K)}"
                                                 for q, name in (("y", "yes"), ("n", "no"), ("c", "can't tell"))))
        print("  wrong: " + (", ".join(f"{i} (said {x}, is {k['key']})" for i, (x, k) in enumerate(zip(a, K), 1) if x != k["key"]) or "none"))


if __name__ == "__main__":
    dict(make=make, score=score)[sys.argv[1]](*sys.argv[2:])
