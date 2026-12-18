"""Independent support-by-support replay. Exact for each binary64 teacher."""
from fractions import Fraction as Q
from math import sqrt
from itertools import combinations
from random import Random
from statistics import median
import json


def unit(v):
    s = sqrt(sum(x*x for x in v))
    return [x/s for x in v]


def test(a, b, rank):
    a, b = list(map(Q, a)), list(map(Q, b))
    n = len(a)
    A, B = [sum(x*x for x in u) for u in (a, b)]
    d = [x-y for x, y in zip(a, b)]
    # Signs of all weighted coordinates are constant inside each cell.
    cuts = sorted({Q(0), Q(1)} | {-y/z for y,z in zip(b,d) if z and 0 < -y/z < 1})
    cells = []
    for l, h in zip(cuts, cuts[1:]):
        sign = [1 if y+z*(l+h)/2 >= 0 else -1 for y,z in zip(b,d)]
        cells.append((l,h,[s*y for s,y in zip(sign,b)], [s*z for s,z in zip(sign,d)]))
    optimum = tuned = refit = Q(100)
    bound = Q(-100)
    for S in combinations(range(n), rank):
        c = sum(d[i]**2 for i in S)
        f = A - sum(a[i]**2 for i in S)
        g = B - sum(b[i]**2 for i in S)
        center = (f+c-g)/(2*c) if c else Q(0)

        def worst(t):
            return max(f + (1-t)**2*c, g + t*t*c)

        unrestricted = worst(min(1, max(0, center)))
        optimum = min(optimum, unrestricted)
        for l, h, y, z in cells:
            # Intersect affine inequalities, retaining singleton intervals.
            for i in S:
                for j in range(n):
                    if j in S:
                        continue
                    slope, rhs = z[i]-z[j], y[j]-y[i]
                    if slope > 0:
                        l = max(l, rhs/slope)
                    elif slope < 0:
                        h = min(h, rhs/slope)
                    elif rhs > 0:
                        h = -1
            if l <= h:
                p = min(h, max(l, center))
                tuned = min(tuned, worst(p))
                refit = min(refit, unrestricted)
                bound = max(bound, p*f + (1-p)*g + p*(1-p)*c)
    assert bound <= optimum <= refit <= tuned
    return dict(weight_bound=float(bound), best_fixed=float(optimum),
                best_retuned=float(tuned), best_refit=float(refit))


def replay():
    rng = Random(2761)
    for mode, shift in [("independent",0), ("similar",1), ("opposed",-1)]:
        for trial in range(80):
            a, z = [unit([rng.gauss(0,1) for _ in range(5)]) for _ in range(2)]
            b = unit([shift*x+y for x,y in zip(a,z)])
            yield dict(mode=mode, trial=trial, a=a, b=b, B2=test(a,b,2), B3=test(a,b,3))


def summary(rows):
    eps = 1e-8
    v = [r["B2"] for r in rows]
    gaps = [r["best_fixed"]-r["weight_bound"] for r in v]
    out = dict(n=len(rows), median_gap=median(gaps), maximum_gap=max(gaps),
               gap=sum(g > eps for g in gaps))
    for key in ["best_fixed", "best_retuned", "best_refit"]:
        out[key] = dict(miss_opt_2=sum(r[key] > r["best_fixed"]+eps for r in v),
            miss_bound_3=sum(r["B3"][key] > r["B2"]["weight_bound"]+eps for r in rows),
            miss_opt_3=sum(r["B3"][key] > r["B3"]["best_fixed"]+eps for r in rows))
    return out


if __name__ == "__main__":
    import sys
    rows = list(replay())
    if "--rows" in sys.argv:
        print(json.dumps(rows))
    else:
        print(json.dumps({"overall":summary(rows), **{m:summary([r for r in rows if r["mode"]==m])
                         for m in ("independent","similar","opposed")}}, indent=2))
