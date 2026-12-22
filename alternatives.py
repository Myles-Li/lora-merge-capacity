"""Find strict reversals with or without a rank cap. Each query may use a different merge."""
import check as ck
import numpy as np
import solve
import sympy as sp


def alternative(tasks, X, frozen, leader, rival, ns, target=.0001):
    """The search is heuristic. No negative answer is inferred from a miss."""
    x = np.array([np.asarray(u,float).ravel() for u in X])
    lo, hi = 0., 1.
    for _ in range(32):
        w = (lo + hi)/2
        gram = np.stack([w*g + (1-w)*f for (d,g),(e,f) in zip(ns[0][0],ns[1][0])])
        Y = np.stack([w*d@g + (1-w)*e@f for (d,g),(e,f) in zip(ns[0][0],ns[1][0])])
        Z = np.linalg.inv(gram)
        C = Y@Z
        ray = (Z@x[...,None])[...,0]
        h = (x*ray).sum()
        if h <= 0:
            return None,None
        gap = float(frozen[leader]-frozen[rival])+((C[:,leader]-C[:,rival])*x).sum()
        step = max(0,gap+target)/(2*h)
        C[:,leader] -= step*ray
        C[:,rival] += step*ray
        f,g = solve.loss(ns,C)
        if max(f,g) < 0:
            # Freeze a rational witness. Recompute both original losses and the actual score.
            mats = [sp.Matrix([[sp.Rational(round(float(v)*10**10),10**10)
                                for v in row] for row in M]) for M in C]
            if all(sum(ck.norm2(M-d,G) for M,(d,G) in zip(mats,layers))<=s
                   for layers,s in tasks):
                z = frozen + sum((M*u for M,u in zip(mats,X)),sp.zeros(len(frozen),1))
                if z[rival] > z[leader]:
                    return [ck.encode(M) for M in mats],None
        if f>g:
            lo = w
        else:
            hi = w
    return None, round(w*10**9)


def unrestricted(tasks, U, B, ids, selected, free, locked):
    """Prove each decision fixed or exhibit a strict reversal. Leave failures open."""
    import decisions as dc
    from fit_regions import propose
    out, extra, unresolved = {}, {}, []
    ns = solve.numeric(tasks)
    for j,id_ in enumerate(ids):
        if free[j] is not None:
            continue
        x = [u[:,j] for u in U]
        z = B[:,j]
        pred = z + sum((M*u for M,u in zip(selected,x)),sp.zeros(len(z),1))
        a = dc.winner(list(pred))[0]
        proofs = {}
        for b in sorted(range(len(z)),key=lambda b:-pred[b]):
            if b==a:
                continue
            alt,num = alternative(tasks,x,z,a,b,ns)
            if alt is not None:
                # For a fixed decision, also seek a material reversal in raw score units.
                if locked[j] is not None:
                    far,_ = alternative(tasks,x,z,a,b,ns,target=32)
                    if far is not None:
                        alt = far
                out[int(id_)] = dict(leader=int(a),rival=int(b),matrices=alt)
                break
            if num is None:
                continue
            p = sp.Rational(num,10**9)
            choice = [str(p),str(1-p)]
            reg = dc.region(tasks,(4,4),propose(tasks,choice))
            if reg.beats(x,z)[0][a] & (1<<b):
                proofs[int(b)] = choice
        else:
            if len(proofs)==len(pred)-1:
                extra[int(id_)] = proofs
            else:
                unresolved.append(int(id_))
    return out,extra,unresolved


def restricted(tasks, U, B, ids, chosen, locked, plans):
    """Find strict reversals inside the rank budget. Keep a row or column space
    fixed at a refit. All accepted changes are rechecked after rationalization.
    """
    ns = solve.numeric(tasks)
    budget = sum(next(iter(plans)))
    x = np.asarray([np.array(q,float) for q in U])
    f = np.asarray(B,float)
    models = []
    for r in plans:
        p,center = solve.tune(ns,budget,r)
        models.append((p,center,r))
    out = {}
    for p,center,r in models:
        if max(solve.loss(ns,center))>1e-6:
            continue
        # Orthogonal directions in the pooled input metric.
        masks=[]
        for l,C in enumerate(center):
            gram = sum(w*row[l][1] for w,(row,_) in zip(p,ns))
            left,_,vt = np.linalg.svd(C,full_matrices=False)
            P = left[:,:r[l]]
            V = vt[:r[l]]
            masks.append([(np.eye(5), V.T@np.linalg.inv(V@gram@V.T)@V),
                          (P@P.T,np.linalg.inv(gram))])
        z = f+sum(m@u for m,u in zip(center,x))
        for j,id_ in enumerate(ids):
            if locked[j] is not None or int(id_) in out:
                continue
            score = B[:,j]+sum((m*u[:,j] for m,u in zip(chosen,U)),sp.zeros(5,1))
            a = int(max(range(5),key=lambda k:score[k]))
            for b in np.argsort(-z[:,j]):
                if b==a:
                    continue
                diff = z[a,j]-z[b,j]
                for ix in [(0,0),(1,1),(0,1),(1,0)]:
                    rays=[]
                    for l,k in enumerate(ix):
                        P,A=masks[l][k]
                        rays.append(np.outer(P[:,a]-P[:,b], A@x[l,:,j]))
                    h = sum((v[a]-v[b])@u[:,j] for v,u in zip(rays,x))
                    if h<=1e-18:
                        continue
                    alt=[m-max(0,diff+.0001)*v/h for m,v in zip(center,rays)]
                    if max(solve.loss(ns,alt))>0:
                        continue
                    fac=solve.pack(alt,10**8)
                    N=[ck.mat(t["B"])*ck.mat(t["A"]) if t else sp.zeros(5,4) for t in fac]
                    if sum(m.rank() for m in N)>budget:
                        continue
                    if any(sum(ck.norm2(m-d,g) for m,(d,g) in zip(N,layer))>s
                           for layer,s in tasks):
                        continue
                    actual = B[:,j]+sum((m*u[:,j] for m,u in zip(N,U)),sp.zeros(5,1))
                    if actual[b]>actual[a]:
                        out[int(id_)]=dict(leader=a,rival=int(b),merge=fac)
                        break
                if int(id_) in out:
                    break
    return out
