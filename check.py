"""Exact verifier for small rational instances. No floating-point solver required."""
import json
import sys
from fractions import Fraction
import sympy as sp


def require(ok, message="invalid certificate"):
    if not ok:
        raise ValueError(message)


def load(path):
    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), "duplicate key")
        return d
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_float=str, object_pairs_hook=unique)


def number(x):
    require(type(x) in (int, str), "use integers or rational/decimal strings")
    f = Fraction(x)
    return sp.Rational(f.numerator, f.denominator)


def mat(x):
    require(isinstance(x, list) and x and all(isinstance(r, list) and r and
            len(r) == len(x[0]) for r in x), "expected nonempty rectangular array")
    return sp.Matrix([[number(v) for v in r] for r in x])


def encode(A):
    return [[str(x) for x in row] for row in A.tolist()]


def psd(A):
    if A != A.T:
        return False
    while A.rows:
        a, v = A[0, 0], A[1:, :1]
        if a < 0 or (a == 0 and any(v)):
            return False
        A = A[1:, 1:]
        if a:
            A -= v * v.T / a
    return True


def norm2(A, G):
    return (A * G * A.T).trace()


def read(data):
    require(set(data) == {"tasks"} and data["tasks"], "need tasks")
    tasks = []
    for t in data["tasks"]:
        require(set(t) == {"c", "t", "layers"} and t["layers"], "need c,t,layers")
        c, tau = number(t["c"]), number(t["t"])
        require(c > 0 and tau >= 0, "invalid scale or tolerance")
        blocks = []
        for layer in t["layers"]:
            key = "X" if "X" in layer else "G"
            if "D" in layer:
                require(set(layer) == {"D", key}, "ambiguous dense update")
                D = mat(layer["D"])
            else:
                require(set(layer) == {"A", "B", "scale", key}, "need scale * B @ A")
                D = number(layer["scale"]) * mat(layer["B"]) * mat(layer["A"])
            G = mat(layer[key])
            if key == "X":
                G = G * G.T
            require(G.shape == (D.cols, D.cols) and psd(G), "bad Gram")
            blocks.append((D, G))
        dims = [d.shape for d, _ in blocks]
        if tasks:
            require(dims == [d.shape for d, _ in tasks[0][0]], "layer mismatch")
        tasks.append((blocks, c*tau))
    return tasks


def limits(tasks):
    return tuple(min(d.shape) for d, _ in tasks[0][0])


def splits(caps, b):
    """All undominated allocations at total rank b."""
    if not caps:
        if b == 0:
            yield ()
        return
    for r in range(max(0, b-sum(caps[1:])), min(caps[0], b)+1):
        for tail in splits(caps[1:], b-r):
            yield (r,) + tail


def spectral_upper(K):
    if K.is_diagonal():
        return sorted(K.diagonal(), reverse=True)
    # Isolate every distinct real root of the rational characteristic
    # polynomial. Include repeated eigenvalues with their multiplicities.
    roots = sp.Poly(K.charpoly().as_expr()).intervals(eps=sp.Rational(1, 10**22))
    values = [hi for (_, hi), mult in roots for _ in range(mult)]
    require(len(values) == K.rows)
    return sorted(values, reverse=True)


def test(tasks, weights):
    p = list(map(number, weights))
    require(len(p) == len(tasks) and min(p) >= 0 and sum(p) > 0)
    p = [w / sum(p) for w in p]
    base = -sum(w*s for w, (_, s) in zip(p, tasks))
    gains = []
    for layer in zip(*(blocks for blocks, _ in tasks)):
        D, G = layer[0]
        A, T = sp.zeros(*G.shape), sp.zeros(*D.shape)
        for w, (D, G) in zip(p, layer):
            A += w*G
            T += w*D*G
            base += w*norm2(D, G)
        I = list(A.rref()[1])
        if I:
            H = T[:, I]
            K = H * A.extract(I, I).inv() * H.T
            values = spectral_upper(K)
        else:
            values = [sp.S.Zero]*D.rows
        gains.append(values[:min(D.shape)])
    return base, gains


def global_bound(tasks, weights):
    gap, gains = test(tasks, weights)
    vals = sorted([x for v in gains for x in v], reverse=True)
    for r, gain in enumerate(vals):
        if gap <= 0:
            return r
        gap -= gain
    return len(vals) + (1 if gap > 0 else 0)


def primal(tasks, merge):
    require(len(merge) == len(limits(tasks)))
    M = []
    for block, (D, _) in zip(merge, tasks[0][0]):
        if block is None:
            m = sp.zeros(*D.shape)
        else:
            require(set(block) == {"B", "A"})
            m = mat(block["B"]) * mat(block["A"])
        require(m.shape == D.shape)
        M.append(m)
    errors = [sum(norm2(m-d, g) for m, (d, g) in zip(M, layer))
              for layer, _ in tasks]
    require(all(e <= s for e, (_, s) in zip(errors, tasks)), "over tolerance")
    return [m.rank() for m in M], errors


def relaxation(tasks, blocks):
    require(len(blocks) == len(limits(tasks)))
    errors = [sp.S.Zero]*len(tasks)
    tr = sp.S.Zero
    for j, block in enumerate(blocks):
        P, V = mat(block["P"]), mat(block["V"])
        require(psd(P) and psd(sp.eye(P.rows)-P))
        tr += P.trace()
        for i, (layers, _) in enumerate(tasks):
            D, G = layers[j]
            require(D.shape == V.shape and P.rows == D.rows)
            errors[i] += norm2(D, G) + (P*(V*G*V.T - 2*V*G*D.T)).trace()
    require(all(e <= s for e, (_, s) in zip(errors, tasks)), "bad relaxation")
    return int(sp.ceiling(tr))


def verify(data, cert):
    tasks = read(data)
    caps = limits(tasks)
    n = sum(caps)
    lo = max([0] + [global_bound(tasks, p) for p in cert.get("weights", [])])
    if lo > n:
        return dict(status="infeasible", B="infinity", R="infinity")
    rlo = lo
    if "exclude" in cert:
        e = cert["exclude"]
        b = e["budget"]
        require(type(b) is int and 0 <= b <= n)
        for ranks, p in zip(splits(caps, b), e["weights"], strict=True):
            gap, gains = test(tasks, p)
            require(gap > sum(sum(g[:r]) for g, r in zip(gains, ranks)),
                    "allocation not excluded")
        rlo = max(rlo, b+1)
        if rlo > n:
            return dict(status="infeasible", B="infinity", R="infinity")
    out = {}
    hi = rhi = None
    if "merge" in cert:
        ranks, errors = primal(tasks, cert["merge"])
        out.update(ranks=ranks, errors=list(map(str, errors)),
                   caps=[str(s) for _, s in tasks])
        hi = rhi = sum(ranks)
    if "lift" in cert:
        b = relaxation(tasks, cert["lift"])
        hi = b if hi is None else min(hi, b)
    if hi is not None:
        bound = min(n, hi+len(tasks)-1) if hi else 0
        if "lift" in cert:
            # Theorem 5 applied to separately rounded trace caps.
            sep = sum(int(sp.ceiling(mat(x["P"]).trace())) for x in cert["lift"])
            bound = min(bound, sep+(len(tasks)-1)//2)
        rhi = bound if rhi is None else min(rhi, bound)
        require(lo <= hi and rlo <= rhi)
    lo = max(lo, rlo-len(tasks)+1, 1 if rlo else 0)
    out.update(B=[lo, hi], R=[rlo, rhi], status="unknown" if rhi is None else
               ("exact" if rhi == rlo else "bounded"))
    return out


if __name__ == "__main__":
    instance, report = map(load, sys.argv[1:])
    result = verify(instance, report["certificate"])
    require(result == report["result"], "incorrect reported result")
    print(json.dumps(result, indent=2))
