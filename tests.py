import solve
import check as ck
from copy import deepcopy
from itertools import combinations, product
from unittest import TestCase, main, mock
import numpy as np
import sympy as sp


def scalar(targets, caps):
    return {"tasks":[dict(c=1, t=s, layers=[dict(D=[[x]], X=[[1]]) for x in row])
                     for row, s in zip(targets, caps, strict=True)]}


def single(D, X, t):
    return dict(c=1, t=t, layers=[dict(D=D, X=X)])


class Tests(TestCase):
    def test_gap(self):
        data = ck.load("example.json")
        cert = ck.load("example-report.json")["certificate"]
        self.assertEqual(ck.verify(data, cert)["R"], [2,2])
        self.assertEqual(solve.solve(data)["result"]["B"], [1,1])
        for key in ["merge", "lift", "exclude", "weights"]:
            c = deepcopy(cert)
            if key == "merge":
                c[key][0]["B"][0][0] = "5/4"
            if key == "lift":
                c[key][0]["P"] = [["1.000000000000000001"]]
            if key == "exclude":
                c[key]["weights"].pop()
            if key == "weights":
                c[key][0][0] = -1
            with self.assertRaises(ValueError):
                ck.verify(data, c)

    def test_boundaries(self):
        cases = [
            ([[1],[-1]], [1,1], [0,0]),
            ([[1],[-1]], [0,0], "infinity"),
            ([[1],[1]], [0,0], [1,1]),
            ([[1,1]], [0], [2,2]),
            ([[1]], ["0.99999999999999999999999999"], [1,1]),
            ([[0,0],[0,0]], [0,0], [0,0]),
            ([[1,0,0],[0,1,0],[0,0,1]], ["8/9"]*3, [3,3])]
        for D,t,R in cases:
            self.assertEqual(solve.solve(scalar(D,t))["result"]["R"], R)
        with self.assertRaises(ValueError):
            ck.primal(ck.read(scalar([[1]],["0.99999999999999999999999999"])), [None])

    def test_ambiguous(self):
        a = ck.load("example.json")
        for change in [dict(c=0),dict(t=-1),dict(layers=[dict(D=[[1]],G=[[-1]])]),
                       dict(layers=[dict(D=[[1]],G=[[1]],X=[[1]])]),
                       dict(layers=[dict(D=[[1,1]],G=[[0,1],[1,1]])])]:
            bad = deepcopy(a)
            bad["tasks"][0].update(change)
            with self.assertRaises(ValueError):
                ck.read(bad)

    def test_singular_and_scaling(self):
        # Same two rank-one actions in separate layers of unequal shapes.
        d = dict(tasks=[dict(c=3, t=0, layers=[
            dict(A=[[1,2,3]], B=[[2],[3]], scale="-2/3", X=[[1],[0],[0]]),
            dict(D=[[0],[0],[0]], G=[[0]])]),
            dict(c="2/7", t=0, layers=[
            dict(D=[[0]*3]*2, X=[[0],[0],[0]]), dict(D=[[0],[1],[2]], X=[[3]])])])
        result = solve.solve(d)["result"]
        self.assertEqual(result["ranks"], [1,1])
        self.assertEqual(result["errors"], ["0","0"])
        self.assertEqual(result["R"], [2,2])
        q = ck.read(d)
        self.assertEqual(q[0][0][0][0][1,2], -6)

    def test_singular_lift(self):
        # Output dimension 2, input dimension 3. P has eigenvalues 1/2 and 0.
        P = sp.ones(2, 2) / 4
        V = sp.Matrix([[2,-1,3], [0,1,-1]])
        M, W = P*V, V.T*P*V
        N = sp.Matrix([[1,0,0], [-1,0,0]])

        def block(A, B):
            return P.row_join(A).col_join(A.T.row_join(B))

        self.assertTrue(ck.psd(block(M, W)))
        self.assertTrue(ck.psd(block(M, W + sp.eye(3))))
        self.assertFalse(ck.psd(block(M + N, W + 100*sp.eye(3))))
        self.assertFalse(ck.psd(block(M, W - sp.eye(3)/10**30)))

        # Compute the lifted errors from the Gram formula, independently of
        # the verifier's factor expansion. The same V works for both tasks.
        tasks = [single([[1,0,1]]*2, [[1,1],[1,0],[0,1]], 5),
                 single([[0,2,0]]*2, [[1,0],[1,1],[0,0]], 13)]
        parsed = ck.read(dict(tasks=tasks))
        for ((D, G),), cap in parsed:
            self.assertEqual((G.T*(W - M.T*D - D.T*M + D.T*D)).trace(), cap)
        for Z in (V, V + 17*N):
            self.assertEqual(P*Z, M)
            self.assertEqual(Z.T*P*Z, W)
            rows = [[int(x) for x in row] for row in Z.tolist()]
            cert = [dict(P=[["1/4"]*2]*2, V=rows)]
            self.assertEqual(ck.relaxation(parsed, cert), 1)
            with self.assertRaises(ValueError):
                ck.relaxation([parsed[0], (parsed[1][0], 13-sp.Rational(1, 10**30))], cert)

    def test_spectrum(self):
        I = sp.eye(3)
        self.assertEqual(ck.spectral_upper(2*I), [2,2,2])
        G = sp.Matrix([[2,1,0],[1,2,0],[0,0,3]])
        hi = ck.spectral_upper(G)
        self.assertEqual(hi,[3,3,1])
        hi = ck.spectral_upper(sp.Matrix([[2,1],[1,1]]))
        self.assertTrue(hi[0] >= (3+sp.sqrt(5))/2)
        data = dict(tasks=[single([[1,0],[0,1]], [[1,0],[0,1]], 1)])
        self.assertEqual(solve.solve(data)["result"]["R"], [1,1])

    def test_fixed_caps(self):
        # A convex witness with traces one and two task constraints.
        d = dict(tasks=[single([[1,0],[0,1]],x,"1/2")
                        for x in [[[1],[0]], [[0],[1]]]])
        cert = dict(weights=[[1,1]],lift=[dict(P=[["1/2",0],[0,"1/2"]], V=[[1,0],[0,1]])])
        self.assertEqual(ck.verify(d,cert)["R"],[1,1])

    def test_rotation(self):
        d = dict(tasks=[single([[1,0],[0,1]],x,"1/2")
                        for x in [[[1],[0]], [[0],[1]]]])
        rep = solve.solve(d)
        self.assertEqual(rep["result"]["R"], [1,1])
        self.assertEqual(rep["result"]["errors"], ["1/2","1/2"])
        self.assertEqual(rep["result"]["ranks"], [1])

    def test_three_lines(self):
        tasks = []
        for u in [[1,0],["3/5","4/5"],["3/5","-4/5"]]:
            tasks.append(single([[1,0],[0,1]],[[x] for x in u],"1/2"))
        data = dict(tasks=tasks)
        cert = dict(weights=[[1,1,1]], lift=[dict(P=[["1/2",0],[0,"1/2"]],V=[[1,0],[0,1]])])
        res = ck.verify(data,cert)
        self.assertEqual(res["B"],[1,1])
        self.assertEqual(res["R"],[1,2])  # rank one ruled out separately in paper
        r = solve.solve(data)
        self.assertEqual(r["result"]["R"],[1,2])

    def test_failure_is_not_infeasibility(self):
        data = scalar([[1,0],[0,1]],["3/4"]*2)
        with mock.patch("lift.solve", side_effect=RuntimeError("solver unavailable")):
            out = solve.solve(data, max_splits=0)
        self.assertEqual(out["result"]["status"],"bounded")
        self.assertEqual(ck.verify(data,{} )["status"],"unknown")
        self.assertEqual(ck.verify(data,{} )["R"],[0,None])

    def test_partition(self):
        for v in [[1,2,3], [2,2,2], [3,4,6], [2,5,4,7]]:
            n = len(v)
            u = [sp.Rational(2*n*x-sum(v), 4*n*sum(v)) for x in v+[0]*n]
            t = str(n+sum(y*y for y in u))
            d = scalar([[str(1+sign*y) for y in u] for sign in (1,-1)], [t,t])
            yes = any(2*sum(s)==sum(v) for j in range(n+1) for s in combinations(v,j))
            # Average of complementary supports attains the cap at budget n.
            ck.verify(d, dict(lift=[dict(P=[["1/2"]],V=[[1]]) for _ in u]))
            result = solve.solve(d, use_sdp=False)["result"]
            self.assertEqual(result["R"], [n+int(not yes)]*2)

    def test_matrix_oracle(self):
        # Independent least squares via concatenated weighted samples and SVD.
        rng = np.random.default_rng(7613)
        for k in (1,2,4):
            for trial in range(4):
                T, raw = [], []
                for _ in range(k):
                    pairs = []
                    for m,n in [(2,3),(3,2)]:
                        D = rng.integers(-3,4,(m,n))
                        X = rng.integers(-2,3,(n,trial+1))
                        pairs.append((D,X))
                    T.append(([(d,x@x.T) for d,x in pairs],0))
                    raw.append(pairs)
                p = rng.integers(0,4,k)
                p[-1] = 2
                p = p / p.sum()
                costs = []
                for l in range(2):
                    X = np.hstack([w**.5*r[l][1] for w,r in zip(p,raw)])
                    Y = np.hstack([w**.5*r[l][0]@r[l][1] for w,r in zip(p,raw)])
                    pred = np.linalg.lstsq(X.T,Y.T,rcond=1e-12)[0].T @ X
                    gains = np.linalg.svd(pred, compute_uv=False)**2
                    costs.append([np.sum(Y**2)-sum(gains[:r]) for r in range(3)])
                for b in range(5):
                    direct = min(costs[0][i]+costs[1][j]
                                 for i,j in product(range(3),repeat=2) if i+j<=b)
                    M = solve.oracle(T,p,b)
                    actual = sum(w*sum(np.linalg.norm((m-d)@x)**2
                                 for m,(d,x) in zip(M,r)) for w,r in zip(p,raw))
                    self.assertAlmostEqual(direct,actual,places=7)


if __name__ == "__main__":
    main(verbosity=2)
