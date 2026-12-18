"""CPU search. Every published bound is recomputed by the rational checker."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import json
from itertools import islice
from fractions import Fraction
import numpy as np
from scipy.optimize import minimize
import sympy as sp
import check as ck


def numeric(tasks):
    return [([(np.asarray(D, float), np.asarray(G, float)) for D, G in blocks],
             float(s)) for blocks, s in tasks]


def loss(tasks, M):
    return np.array([sum(np.sum(((m-d) @ g)*(m-d)) for m, (d, g) in zip(M, blocks))
                     - s for blocks, s in tasks])


def oracle(tasks, p, b, ranks=None):
    rows = []
    for layer in zip(*(blocks for blocks, _ in tasks)):
        G = sum(w*g for w, (_, g) in zip(p, layer))
        T = sum(w*d @ g for w, (d, g) in zip(p, layer))
        V = T @ np.linalg.pinv(G, hermitian=True)
        K = V @ T.T
        e, U = np.linalg.eigh((K+K.T)/2)
        rows.append((e[::-1][:min(T.shape)], U[:, ::-1], V))
    if ranks is None:
        picks = sorted([(v, i) for i, (values, _, _) in enumerate(rows)
                        for v in values], reverse=True)[:b]
        ranks = [sum(i == j for _, j in picks) for i in range(len(rows))]
    return [U[:, :r] @ (U[:, :r].T @ V) for (_, U, V), r in zip(rows, ranks)]


def tune(tasks, b, ranks=None):
    k = len(tasks)

    def f(p):
        M = oracle(tasks, p, b, ranks)
        g = loss(tasks, M)
        return -p @ g, -g

    p = np.ones(k)/k
    if k == 2:
        a, c = 0., 1.
        for _ in range(45):
            x = (a+c)*.5
            grad = f(np.array([x, 1-x]))[1]
            if grad[0] > grad[1]:
                c = x
            else:
                a = x
        p = np.array([x, 1-x])
    elif k > 2:
        ans = minimize(f, p, jac=True, method="SLSQP", bounds=[(0, 1)]*k,
                       constraints=dict(type="eq", fun=lambda x: x.sum()-1),
                       options=dict(ftol=1e-12, maxiter=80))
        p = np.maximum(0, ans.x)
        p /= p.sum()
    return p, oracle(tasks, p, b, ranks)


def rational(x, den):
    return str(Fraction(float(x)).limit_denominator(den))


def weights(p):
    return [rational(x, 10**8) for x in p]


def encode(A, den):
    return [[rational(x, den) for x in row] for row in A]


def pack(M, den):
    result = []
    for m in M:
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        r = sum(s > 1e-10)
        if not r:
            result.append(None)
        elif r == min(m.shape):
            result.append(dict(B=encode(m, den), A=encode(np.eye(m.shape[1]), den)))
        else:
            result.append(dict(B=encode(u[:, :r]*s[:r], den), A=encode(vt[:r], den)))
    return result


def exact_normal(tasks, p):
    vals = list(map(ck.number, p))
    merge = []
    for layer in zip(*(blocks for blocks, _ in tasks)):
        D, G = layer[0]
        A, T = sp.zeros(*G.shape), sp.zeros(*D.shape)
        for w, (d, g) in zip(vals, layer):
            A += w*g
            T += w*d*g
        I = list(A.rref()[1])
        if not I:
            merge.append(None)
        else:
            H = T[:, I] * A.extract(I, I).inv()
            merge.append(dict(B=ck.encode(H), A=ck.encode(sp.eye(A.rows)[I, :])))
    return merge


def rotate(tasks, weights_, ranks):
    """Try to balance a two-task tie at a fixed allocation. Search only."""
    p = np.array([float(Fraction(x)) for x in weights_])
    p /= p.sum()
    if min(p) <= 0:
        return None
    M, swaps = [], []
    for i, (layer, r) in enumerate(zip(zip(*(blocks for blocks, _ in tasks)), ranks)):
        G = sum(w*g for w, (_, g) in zip(p, layer))
        T = sum(w*d @ g for w, (d, g) in zip(p, layer))
        V = T @ np.linalg.pinv(G, hermitian=True)
        K = V @ T.T
        e, U = np.linalg.eigh((K+K.T)/2)
        if not r or r == len(e) or abs(e[-r]-e[-r-1]) > 1e-8*max(1,e[-1]):
            Q = U[:, len(e)-r:]
            M.append(Q @ Q.T @ V)
            continue
        tied = abs(e-e[-r]) <= 1e-8*max(1,e[-1])
        F = U[:, (e>e[-r]) & ~tied]
        W = U[:, tied]
        d, g = layer[0]
        H = V @ g @ V.T - V @ g @ d.T - d @ g @ V.T
        _, R = np.linalg.eigh(W.T @ H @ W)
        W = W @ R
        s = r - F.shape[1]
        M.append((F @ F.T + W[:, :s] @ W[:, :s].T) @ V)
        for j in range(min(s, W.shape[1]-s)):
            swaps.append((i, W[:, j], W[:, -1-j], V))
    if not swaps:
        return None
    for i, a, b, V in swaps:
        left = loss(tasks, M)
        diff = left[1]-left[0]
        if diff <= 0:
            break
        old = M[i] - np.outer(a,a) @ V
        M[i] = old + np.outer(b,b) @ V
        right = loss(tasks, M)
        if right[0] >= right[1]:
            t = diff / (diff + right[0]-right[1])
            v = np.sqrt(1-t)*a + np.sqrt(t)*b
            M[i] = old + np.outer(v,v) @ V
            break
    return M


def solve(data, max_splits=128, use_sdp=True):
    tasks = ck.read(data)
    caps = ck.limits(tasks)
    n, k = sum(caps), len(tasks)
    cert, notes = {}, []
    lo, best = 0, n+1

    def finish():
        return dict(result=ck.verify(data, cert), certificate=cert, diagnostics=notes)

    def offer(blocks):
        nonlocal best
        try:
            ranks, _ = ck.primal(tasks, blocks)
        except ValueError:
            return
        if sum(ranks) < best:
            best = sum(ranks)
            # Re-factor over Q to avoid charging redundant factor columns.
            compact = []
            for b, r in zip(blocks, ranks):
                if r:
                    B, A = (ck.mat(b["B"])*ck.mat(b["A"])).rank_decomposition()
                    compact.append(dict(B=ck.encode(B), A=ck.encode(A)))
                else:
                    compact.append(None)
            cert["merge"] = compact

    def lower(p):
        nonlocal lo
        b = ck.global_bound(tasks, p)
        if b > lo:
            lo, cert["weights"] = b, [p]

    offer([None]*len(caps))
    if not best:
        return finish()
    for p in [[1]*k] + [[int(i == j) for i in range(k)] for j in range(k)]:
        lower(p)
        if lo > n:
            return finish()
        offer(exact_normal(tasks, p))
    try:
        T = numeric(tasks)
        if not all(np.isfinite(s) and all(np.isfinite(d).all() and np.isfinite(g).all()
                   for d, g in blocks) for blocks, s in T):
            raise ArithmeticError("float range")

        def propose(M):
            if max(loss(T, M)) < 1e-6*max(1, max(s for _, s in T)):
                for den in [10**4, 10**10]:
                    offer(pack(M, den))
                    if best > sum(np.linalg.matrix_rank(m) for m in M):
                        offer([dict(B=encode(m, den), A=encode(np.eye(m.shape[1]), den))
                               for m in M])

        if use_sdp and sum((d.rows+d.cols)**2 for d, _ in tasks[0][0]) <= 1200:
            try:
                import lift
                status, blocks, dual = lift.solve(T)
                notes.append("SDP proposal " + status)
                if blocks:
                    if sum(dual) > 1e-12:
                        lower(weights(dual/sum(dual)))
                    propose([m for _, m in blocks])
                    for den in [1000, 10**7]:
                        candidate = [dict(P=encode((P+P.T)/2, den),
                                          V=encode(np.linalg.pinv(P, rcond=1e-8) @ M, den))
                                     for P, M in blocks]
                        try:
                            ck.relaxation(tasks, candidate)
                            cert["lift"] = candidate
                            break
                        except ValueError:
                            pass
                    # Check total-rank truncations of the lifted mean.
                    spectrum = [np.linalg.svd(M, full_matrices=False) for _, M in blocks]
                    cuts = sorted([v for _, s, _ in spectrum for v in s], reverse=True)
                    for v in cuts:
                        propose([(u*(s*(s >= v))) @ a for u, s, a in spectrum])
            except (ImportError, RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
                notes.append("No SDP certificate from " + type(e).__name__)
        else:
            notes.append("SDP omitted")
        b = lo
        while b < best and b <= n:
            p, M = tune(T, b)
            lower(weights(p))
            propose(M)
            if lo > b:
                b = lo
                continue
            if b >= best:
                break
            candidates = list(islice(ck.splits(caps, b), max_splits+1))
            if len(candidates) > max_splits:
                notes.append("allocation limit at " + str(b))
                break
            proofs = []
            for r in candidates:
                p, M = tune(T, b, r)
                propose(M)
                if k == 2 and best > b:
                    rotated = rotate(T, weights(p), r)
                    if rotated is not None:
                        propose(rotated)
                if best <= b:
                    break
                w = weights(p)
                gap, gains = ck.test(tasks, w)
                if gap > sum(sum(g[:d]) for d, g in zip(r, gains)):
                    proofs.append(w)
            if len(proofs) == len(candidates):
                cert["exclude"] = dict(budget=b, weights=proofs)
            b += 1
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
        notes.append("Incomplete search " + type(e).__name__)
    return finish()


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("file")
    cli.add_argument("--max-splits", type=int, default=128)
    cli.add_argument("--no-sdp", action="store_true")
    cli.add_argument("-o", "--output")
    a = cli.parse_args()
    report = solve(ck.load(a.file), max(0, a.max_splits), not a.no_sdp)
    text = json.dumps(report, indent=2)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text+"\n")
    else:
        print(text)
