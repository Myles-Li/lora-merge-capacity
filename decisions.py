"""Exact post-training checks for an additive logit head. No numerical optimizer here."""
from dataclasses import dataclass
from math import lcm
from functools import reduce
from operator import or_
import sympy as sp
from check import require, mat, psd, norm2, number, read, limits, splits, primal


def winner(z):
    """Lowest index resolves a tie. All sufficient tests below are strict."""
    require(len(z) >= 2)
    a = max(range(len(z)), key=z.__getitem__)
    return a, z[a] - max(z[j] for j in range(len(z)) if j != a)


def compare(teacher, errors):
    """One example, branch errors in score units. Supply exact rational inputs."""
    require(len(errors) == 2 and all(len(d) == len(teacher) for d in errors))
    require(all(isinstance(x, (int, sp.Rational)) for row in [teacher, *errors] for x in row))
    a, gap = winner(teacher)
    delta = [x + y for x, y in zip(*errors)]
    new = [x + y for x, y in zip(teacher, delta)]
    b, final_gap = winner(new)
    e = sum(v*v for d in errors for v in d)
    n = sum(v*v for v in delta)
    branch = gap**2 > 4*e
    summed = gap**2 > 2*n
    spread = gap > max(delta) - min(delta)
    direct = all(teacher[a]-teacher[j] > delta[j]-delta[a]
                 for j in range(len(new)) if j != a)
    require((not branch or summed) and (not summed or spread) and (not spread or direct))
    require(bool(direct) == (a == b and final_gap > 0))
    return dict(old=a, new=b, margin=gap, final_margin=final_gap,
                branch=bool(branch), summed=bool(summed), spread=bool(spread),
                strict=bool(direct), energy=e, net_energy=n)


def guaranteed_count(margins, budget):
    """Lower bound on the number kept using only the two-branch batch energy and margins."""
    require(all(isinstance(x, (int, sp.Rational)) and x >= 0 for x in [budget, *margins]))
    cost = 0
    for j, m in enumerate(sorted(margins)):
        cost += m*m
        if cost > 4*budget:
            return len(margins) - j
    return 0


@dataclass(frozen=True)
class Region:
    center: tuple
    inverse: tuple
    radius2: sp.Rational

    def beats(self, X, base):
        """For each column and each possible leader, a bit mask of beaten rivals."""
        require(self.radius2 >= 0 and len(X) == len(self.center))
        require(base.rows >= 2 and all(x.cols == base.cols for x in X))
        require(all(isinstance(n, sp.Rational) for A in [base, *X] for n in A))
        # Clear denominators once per matrix. The comparisons use Python integers.
        def clear(A):
            den = lcm(*(int(n.q) for n in A))
            return den, [[int(n.p)*(den//int(n.q)) for n in row] for row in A.tolist()]
        db,z = clear(base)
        den_h = 1
        lev = [0]*base.cols
        for C,B,x in zip(self.center,self.inverse,X,strict=True):
            dc,c = clear(C)
            di,inv = clear(B)
            dx,xx = clear(x)
            dz = dc*dx
            dh = di*dx*dx
            require(len(xx)==C.cols and len(z)==C.rows)
            cols = list(zip(*xx))
            for a,row in enumerate(c):
                z[a] = [v*dz + db*sum(i*j for i,j in zip(row,u))
                        for v,u in zip(z[a],cols)]
            db *= dz
            lev = [v*dh + den_h*sum(i*sum(k*j for k,j in zip(r,u)) for i,r in zip(u,inv))
                   for v,u in zip(lev,cols)]
            den_h *= dh
        out = []
        left = den_h * int(self.radius2.q)
        right = 2 * int(self.radius2.p) * db**2
        for scores,h in zip(zip(*z),lev):
            require(h >= 0)
            out.append(tuple(sum(1<<j for j,t in enumerate(scores)
                                 if s > t and (s-t)**2*left > right*h)
                             for s in scores))
        return out


def join(votes, n, classes):
    """For each split and rival, any verified witness suffices. Require all splits."""
    require(votes and all(votes))
    needed = (1 << classes)-1
    result = []
    for j in range(n):
        possible = []
        for a in range(classes):
            if all(reduce(or_,(mask[j][a] for mask in group),1<<a) == needed for group in votes):
                possible.append(a)
        require(len(possible) <= 1, "contradiction with nonempty fit set")
        result.append(possible[0] if possible else None)
    return result


def region(tasks, ranks, witness):
    """Validate the quadratic identity and the two PSD conditions per layer.
    Negative radius excludes the allocation. Otherwise require a definite metric.
    """
    p = [number(z) for z in witness["weights"]]
    require(len(p) == len(tasks) and min(p) >= 0 and sum(p) == 1)
    require(len(ranks) == len(witness["blocks"]) == len(limits(tasks)))
    rad = sum(w*s for w, (_, s) in zip(p, tasks))
    centers, inverses = [], []
    for l,(r,part) in enumerate(zip(ranks,witness["blocks"])):
        require(type(r) is int and r >= 0)
        C,H,R = [mat(part[k]) for k in ("center","metric","residual")]
        a = number(part["price"])
        m,n = tasks[0][0][l][0].shape
        require(C.shape == (m,n) and H.shape == (n,n) and R.shape == (m,m))
        require(a >= 0 and psd(R) and psd(H))
        G,Y = sp.zeros(n), sp.zeros(m,n)
        for w,(layers,_) in zip(p,tasks):
            D,g = layers[l]
            G += w*g
            Y += w*D*g
            rad -= w*norm2(D,g)
        J = Y - C*H
        block = (R + a*sp.eye(m)).row_join(J).col_join(J.T.row_join(G-H))
        require(psd(block), "rank majorant failed")
        rad += norm2(C,H) + R.trace() + a*r
        centers.append(C)
        inverses.append(H.inv() if H.det() else None)
    require(rad < 0 or None not in inverses, "no bounded query region")
    return Region(tuple(centers),tuple(inverses),rad)


def validate(data, package):
    """A feasible merge prevents vacuous universal claims. Ranks are upper caps."""
    tasks = read(data)
    b = package["budget"]
    require(type(b) is int and 0 <= b <= sum(limits(tasks)))
    ranks, _ = primal(tasks,package["merge"])
    require(sum(ranks) <= b)
    plans = {}
    for group in package["plans"]:
        r = tuple(group["ranks"])
        require(r not in plans and group["witnesses"])
        plans[r] = [region(tasks,r,w) for w in group["witnesses"]]
    require(set(plans) == set(splits(limits(tasks),b)), "incomplete rank cover")
    live = {r:g for r,g in plans.items() if all(z.radius2 >= 0 for z in g)}
    require(any(all(x <= y for x,y in zip(ranks,r)) for r in live))
    return live


def predict(live, X, base):
    return join([[z.beats(X,base) for z in group] for group in live.values()],
                base.cols,base.rows)
