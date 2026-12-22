"""Adversarial and exhaustive small checks for decisions.py."""
import unittest
from copy import deepcopy
from itertools import product
import sympy as sp
import decisions as dc
import check as ck
from fit_regions import propose


class Decisions(unittest.TestCase):
    def test_boundaries(self):
        flip = dc.compare([0,4],[[1,-1],[1,-1]])
        self.assertEqual(flip["new"],0)
        self.assertFalse(flip["branch"] or flip["summed"] or flip["spread"] or flip["strict"])
        e = sp.Rational(1,10**30)
        self.assertTrue(dc.compare([0,4+e],[[1,-1],[1,-1]])["branch"])
        # Two large movements cancel. Common offsets preserve the class as well.
        self.assertTrue(dc.compare([1,0],[[10,2],[-10,-2]])["summed"])
        self.assertTrue(dc.compare([1,0],[[99,99],[0,0]])["spread"])
        # The runner-up is unchanged but the third class wins.
        self.assertEqual(dc.compare([2,1,0],[[0,0,2],[0,0,1]])["new"],2)
        self.assertEqual(dc.guaranteed_count([1,2,3],sp.Rational(5,4)),1)
        self.assertEqual(dc.guaranteed_count([0,1,2],0),2)
        with self.assertRaises(ValueError):
            dc.compare([1.,0],[[0,0],[0,0]])

    def test_binary_exhaustion(self):
        for v in product((-1,0,1),repeat=6):
            rec = dc.compare(v[:2],[v[2:4],v[4:]])
            for k in ("branch","summed","spread"):
                if rec[k]:
                    self.assertEqual(rec["old"],rec["new"])
                    self.assertGreater(rec["final_margin"],0)
            if rec["old"]!=rec["new"]:
                self.assertLessEqual(rec["margin"]**2,4*rec["energy"])

    def test_alternating_quantifiers(self):
        # The two witnesses can cover different rivals but every split is required.
        xy = [[(2,0,0)],[(4,0,0)]]
        self.assertEqual(dc.join([xy],1,3),[0])
        self.assertEqual(dc.join([xy,[[(0,5,0)]]],1,3),[None])
        self.assertEqual(dc.join([xy,[[(2,0,0)]]],1,3),[None])

    def test_zero_and_singular(self):
        # Unobserved feature. The same zero calibration budget admits both labels.
        data = dict(tasks=[dict(c=1,t=0,layers=[dict(D=[[0,0],[0,0]],X=[[1],[0]])])])
        tasks = ck.read(data)
        ck.primal(tasks,[None])
        ck.primal(tasks,[dict(B=[[-2],[0]],A=[[0,1]])])
        self.assertEqual(dc.winner([1-2,0])[0],1)
        with self.assertRaises(ValueError):
            propose(tasks,[1])
        data["tasks"][0]["layers"][0]["X"] = [[1,0],[0,1]]
        tasks = ck.read(data)
        cert = propose(tasks,[1])
        pack = dict(budget=0,merge=[None],plans=[dict(ranks=[0],witnesses=[cert])])
        live = dc.validate(data,pack)
        X = [sp.Matrix([[0,1],[0,0]])]
        self.assertEqual(dc.predict(live,X,sp.Matrix([[1,0],[0,0]])),[0,None])

    def test_rank_changes_the_answer(self):
        # Two independent directions, first singular value strictly larger.
        # With cap one, rank one forces diag(2,0). The teacher can reverse a query.
        data = dict(tasks=[dict(c=1,t=1,layers=[dict(D=[[2,0],[0,1]],G=[[1,0],[0,1]])])])
        tasks=ck.read(data)
        row=propose(tasks,[1],(1,))
        pack=dict(budget=1,merge=[dict(B=[[2],[0]],A=[[1,0]])],
                  plans=[dict(ranks=[1],witnesses=[row])])
        Z = sp.Matrix([[sp.Rational(1,2)],[0]])
        X = [sp.Matrix([0,1])]
        live=dc.validate(data,pack)
        self.assertEqual(dc.predict(live,X,Z),[0])
        self.assertEqual(dc.winner([sp.Rational(1,2),1])[0],1)
        for key in ("price","metric","residual","center"):
            bad=deepcopy(pack)
            block=bad["plans"][0]["witnesses"][0]["blocks"][0]
            if key=="price":
                block[key] = "-1"
            else:
                block[key][0][0]="-99"
            with self.assertRaises(ValueError):
                dc.validate(data,bad)
        for key,val in [("merge",[None]),("plans",[]),("budget",0)]:
            with self.assertRaises(ValueError):
                dc.validate(data,dict(pack,**{key:val}))

    def test_missing_split_and_empty_fit(self):
        data = dict(tasks=[dict(c=1,t=2,layers=[dict(D=[[1],[0]],G=[[1]])]*2)])
        tasks=ck.read(data)
        w=propose(tasks,[1])
        plan=dict(budget=1,merge=[None,None],plans=[dict(ranks=[1,0],witnesses=[w])])
        with self.assertRaises(ValueError):
            dc.validate(data,plan)
        plan["plans"].append(dict(ranks=[0,1],witnesses=[w]))
        dc.validate(data,plan)
        data["tasks"][0]["t"]=0
        with self.assertRaises(ValueError):
            dc.validate(data,plan)


if __name__=="__main__":
    unittest.main(verbosity=2)
