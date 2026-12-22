"""Numerical proposals for the rational decision checker. Small full-Gram examples."""
import check as ck
import decisions as dc
import solve
import sympy as sp
import numpy as np


def fixed(A):
    return sp.Matrix([[sp.Rational(round(float(x)*10**10), 10**10) for x in row] for row in A])


def propose(tasks, p, ranks=None, exclude=False):
    """Use singular gaps only to choose metrics. The verifier need not trust the SVD."""
    p = list(map(ck.number,p))
    parts = []
    for l,layer in enumerate(zip(*(blocks for blocks,_ in tasks))):
        m,n = layer[0][0].shape
        G = sum((w*g for w,(_,g) in zip(p,layer)),sp.zeros(n))
        Y = sum((w*d*g for w,(d,g) in zip(p,layer)),sp.zeros(m,n))
        if not G.det():
            raise ValueError("this proposal needs a nonsingular pooled Gram")
        V = Y*G.inv()
        if ranks is None:
            C,H,R,a = V,G,sp.zeros(m),0
        else:
            r = ranks[l]
            K = np.asarray(V*Y.T,float)
            vals,U = np.linalg.eigh((K+K.T)*.5)
            U = U[:,::-1][:,:r]
            C = sp.zeros(m,n) if exclude else fixed(U@(U.T@np.asarray(V,float)))
            vals = np.maximum(vals[::-1],0)
            ratio = 0 if not r or r >= min(n,m) else np.sqrt(vals[r]/max(1e-30,vals[r-1]))
            theta = 1 if exclude else max(1000,round(995000*(1-ratio)))
            H = sp.Rational(theta,10**6)*G
            J = Y-C*H
            K = np.asarray(J*(G-H).inv()*J.T,float)
            vals,U = np.linalg.eigh((K+K.T)*.5)
            price = (max(0,vals[-1]) if r==0 else
                     0 if r>=len(vals) else max(0,(vals[-r]+vals[-r-1])*.5))
            a = sp.Rational(round(price*10**6),10**6)
            scale = max(1,np.max(np.abs(vals)))
            pos = (U*np.maximum(vals-float(a),0))@U.T
            R = fixed((pos+pos.T)*.5 + np.eye(m)*(1e-9*scale+1e-8))
        parts.append(dict(center=ck.encode(C),metric=ck.encode(H),
                          price=str(a),residual=ck.encode(R)))
    return dict(weights=list(map(str,p)),blocks=parts)


def mix(p):
    t = sp.Rational(max(0,min(10**6,round(p*10**6))),10**6)
    return [str(t),str(1-t)]


def fit(data, report):
    """Two-task search. Every radius and exclusion is verified before use."""
    tasks = ck.read(data)
    ck.require(len(tasks)==2)
    merge = report["certificate"]["merge"]
    b = sum(ck.primal(tasks,merge)[0])
    numeric = solve.numeric(tasks)
    plans = []
    for r in ck.splits(ck.limits(tasks),b):
        p,_ = solve.tune(numeric,b,r)
        w = propose(tasks,mix(p[0]),r,exclude=True)
        if dc.region(tasks,r,w).radius2 < 0:
            group = [w]
        else:
            group = [propose(tasks,mix(p[0]+offset),r)
                     for offset in [0,-.01,.01,-.03,.03,-.06,.06]]
        plans.append(dict(ranks=r,witnesses=group))
    package = dict(budget=b,merge=merge,plans=plans)
    dc.validate(data,package)
    return package
