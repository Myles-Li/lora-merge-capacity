"""Second check of saved decisions. It does not import the decision verifier.
Use the saved rational factors, the original training code and the fixed data split.
"""
import csv
import sys
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import numpy as np
import sympy as sp
from sklearn.datasets import load_digits
from digits_demo import build


def check(condition):
    if not condition:
        raise ValueError("decision replay failed")


def matrix(lines):
    return sp.Matrix([[sp.Rational(x) for x in row] for row in lines])


def positive(A):
    # A is symmetric. det(t I + A) has nonnegative coefficients iff A is PSD.
    check(A.T == A and min((-A).charpoly().all_coeffs()) >= 0)


def quadratic(M,G):
    return sum(x*y for x,y in zip(M*G,M))


def weights(grams, teachers, caps, p, plan=None):
    check(len(p)==2 and min(p)>=0 and sum(p)==1)
    centers, inv = [], []
    slack = sum(w*c for w,c in zip(p,caps))
    for l in range(2):
        G,Y = sp.zeros(4),sp.zeros(5,4)
        for i in range(2):
            D,g = teachers[i][l],grams[i][l]
            G += p[i]*g
            Y += p[i]*D*g
            slack -= p[i]*quadratic(D,g)
        if plan is None:
            C,H = Y*G.inv(),G
        else:
            part,r = plan[0][l],plan[1][l]
            C,H,R = map(matrix,[part["center"],part["metric"],part["residual"]])
            a = sp.Rational(part["price"])
            check(a>=0)
            positive(R)
            J = Y-C*H
            block = (G-H).row_join(J.T).col_join(J.row_join(R+a*sp.eye(5)))
            positive(block)
            slack += R.trace()+r*a
        positive(H)
        slack += quadratic(C,H)
        centers.append(C)
        inv.append(H.inv(method="DM"))
    return centers,inv,slack


def columns(A):
    return [tuple(map(F,row)) for row in A.T.tolist()]


def predict(certs,queries,base,leader):
    # For a specific proposed leader test gaps to each rival directly in Fraction.
    n = len(leader)
    wins = [{a} for a in leader]
    for centers,inv,rad in certs:
        check(rad>=0)
        vals = columns(base+centers[0]*queries[0]+centers[1]*queries[1])
        q = [F()]*n
        for h,x in zip(inv,queries):
            for j,(v,y) in enumerate(zip(columns(x),columns(h*x))):
                q[j] += sum(t*u for t,u in zip(v,y))
        for j,(z,a) in enumerate(zip(vals,leader)):
            for i,s in enumerate(z):
                if z[a]>s and (z[a]-s)**2 > 2*F(rad)*q[j]:
                    wins[j].add(i)
    return wins


def verify(path):
    bundle,alts,summary = [json.loads((path/(file+".json")).read_text(encoding="utf8"))
                            for file in ("regions","alternatives","summary")]
    with (path/"rows.csv").open(encoding="utf8") as stream:
        csv.field_size_limit(10**6)
        rows = {(r["model"],int(r["id"])):r for r in csv.DictReader(stream)
                if r["model"].startswith("certificate")}
    data,x,base,teachers,hold,y = build()
    raw = load_digits().target
    random = np.random.default_rng(674)
    idx = [random.permutation(np.flatnonzero(raw%2==i))[500:] for i in (0,1)]
    check(all(np.array_equal(s[128:],h) for s,h in zip(idx,hold)))
    xs = [[sp.Matrix(np.rint(a[s].T*256).astype(int)) for a in x] for s in idx]
    grams = [[u[:,:128]*u[:,:128].T for u in X] for X in xs]
    teachers = [[matrix(m) for m in D] for D in teachers]
    for i,t in enumerate(data["tasks"]):
        for l,d in enumerate(t["layers"]):
            check(matrix(d["G"])==grams[i][l])
            check(matrix(d["B"])*matrix(d["A"])*sp.Rational(d["scale"])==teachers[i][l])
    check(len(rows)==3*sum(map(len,idx)))
    for b,t in [(2,"9/10"),(3,"7/8"),(4,"17/20")]:
        pkg = bundle[str(b)]
        caps = [sp.Rational(t)*sp.Rational(task["c"]) for task in data["tasks"]]
        def feasible(M):
            for i in (0,1):
                check(sum(quadratic(m-d,g) for m,d,g in zip(M,teachers[i],grams[i]))<=caps[i])
        M = [matrix(z["B"])*matrix(z["A"]) for z in pkg["merge"]]
        feasible(M)
        check(sum(m.rank() for m in M)==b==pkg["budget"])
        plans = {}
        for plan in pkg["plans"]:
            r = tuple(plan["ranks"])
            check(len(r)==2 and sum(r)==b and min(r)>=0 and r not in plans)
            plans[r] = [weights(grams,teachers,caps,list(map(sp.Rational,w["weights"])),
                                (w["blocks"],r)) for w in plan["witnesses"]]
        for r in product(range(5),repeat=2):
            if sum(r)<=b:
                check(any(all(i<=j for i,j in zip(r,s)) for s in plans))
        live = [groups for groups in plans.values() if all(k[2]>=0 for k in groups)]
        check(len(live)>0)
        free = [weights(grams,teachers,caps,[sp.Rational(j,20),sp.Rational(20-j,20)])
                for j in range(21)]
        num_reversals = 0
        for i,(ids,X) in enumerate(zip(idx,xs)):
            name = "certificate"+str(b)
            proof = alts[str(b)][str(i)]
            check(not proof["unknown"])
            B = sum((matrix(m)*u for m,u in zip(base,X)),sp.zeros(5,len(ids)))
            pred = columns(B+M[0]*X[0]+M[1]*X[1])
            ref = columns(B+teachers[i][0]*X[0]+teachers[i][1]*X[1])
            lead = [z.index(max(z)) for z in pred]
            wins = predict(free,X,B,lead)
            by_rank = [predict(group,X,B,lead) for group in live]
            for j,k in enumerate(ids):
                r = rows[name,int(k)]
                a = lead[j]
                prev = ref[j].index(max(ref[j]))
                check([int(r[key]) for key in ("old","new","label")]==[prev,a,raw[k]//2])
                check(r["split"]==("cal" if j<128 else "held"))
                delta = [u-v for u,v in zip(pred[j],ref[j])]
                gap = ref[j][prev]-sorted(ref[j])[-2]
                check((r["summed"]=="True") == (gap**2>2*sum(d*d for d in delta)))
                check((r["spread"]=="True") == (gap>max(delta)-min(delta)))
                if str(k) in proof["extra_weights"]:
                    pairs = proof["extra_weights"][str(k)]
                    for opp,w in pairs.items():
                        reg = weights(grams,teachers,caps,list(map(sp.Rational,w)))
                        wins[j].update(predict([reg],[x[:,j] for x in X],B[:,j],[a])[0])
                stable = len(wins[j])==5
                locked = all(len(group[j]|wins[j])==5 for group in by_rank)
                check(r["rank_free_class"]==(str(a) if stable else ""))
                check(r["robust_class"]==(str(a) if locked else ""))
                check((str(k) in proof["reversals"]) == (not stable))
                wide = False
                if not stable:
                    alt = proof["reversals"][str(k)]
                    N = [matrix(mat) for mat in alt["matrices"]]
                    feasible(N)
                    v = B[:,j]+N[0]*X[0][:,j]+N[1]*X[1][:,j]
                    check(v[alt["rival"]]>v[a] and a==alt["leader"])
                    if locked:
                        check(sum(m.rank() for m in N)>b)
                        wide = 10*(max(v)-v[a]) > 256
                    num_reversals += 1
                check(wide == (r["wide_reversal"]=="True"))
                if str(k) in proof["inside"]:
                    alt = proof["inside"][str(k)]
                    N = [matrix(z["B"])*matrix(z["A"]) if z else sp.zeros(5,4) for z in alt["merge"]]
                    feasible(N)
                    check(sum(m.rank() for m in N)<=b and not locked)
                    v = B[:,j]+N[0]*X[0][:,j]+N[1]*X[1][:,j]
                    check(v[alt["rival"]]>v[a] and a==alt["leader"])
                # In this dataset each reported variation also has its own targeted witness.
                check((r["feasible_flip"]=="True") == (str(k) in proof["inside"]))
            for split,part in [("cal",ids[:128]),("held",ids[128:])]:
                key = ("even","odd")[i]+"_"+split
                records = [rows[name,int(k)] for k in part]
                u = summary["uniform"][str(b)][key]
                check(sum(r["feasible_flip"]=="True" for r in records)==u["demonstrated"])
                check(sum(r["robust_class"]!="" for r in records)==u["robust"])
                check(sum(r["robust_class"]==r["old"]==r["label"] for r in records)==u["retain"])
                check(sum(r["rank_free_class"]==r["old"]==r["label"] for r in records)==u["pooled"])
                check(sum(r["robust_class"]!="" and r["robust_class"]!=r["old"]==r["label"]
                          for r in records)==u["force_loss"])
                check(sum(r["rank_free_class"]=="" for r in records)==u["free_varies"])
                check(sum(r["robust_class"]==r["old"]==r["label"] and r["rank_free_class"]==""
                          for r in records)==u["rank_needed"])
                check(sum(r["robust_class"]==r["label"]!=r["old"] for r in records)==u["force_fix"])
                check(sum(r["robust_class"]==r["old"]==r["label"] and r["wide_reversal"]=="True"
                          for r in records)==u["wide"])
                method = summary["methods"][name][key]
                check(sum(r["old"]==r["label"]!=r["new"] for r in records)==method["lost"])
                check(sum(r["old"]!=r["label"]==r["new"] for r in records)==method["fixed"])
                check(sum(r["old"]!=r["new"] for r in records)==method["changed"])
                check(sum(r["new"]==r["label"] for r in records)==method["correct"])
        print("Budget",b,"verified on",sum(map(len,idx)),"queries with",num_reversals,
              "strict reversals after removing the rank bound",flush=True)


if __name__=="__main__":
    verify(Path(sys.argv[1]))
