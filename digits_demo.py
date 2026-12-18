"""Train two small adapters from scratch on real handwriting. No model downloads."""
import solve
import check as ck
import numpy as np
import json
import time
from sklearn.datasets import load_digits


def train(X, y, base, rng):
    A = rng.normal(0, .1, (2,2,4))
    B = np.zeros((2,5,2))
    for _ in range(400):
        pred = sum(x @ w.T for x,w in zip(X,base+B@A))
        prob = np.exp(pred-pred.max(axis=1,keepdims=True))
        prob /= prob.sum(axis=1,keepdims=True)
        prob[np.arange(len(y)),y] -= 1
        grad = np.stack([prob.T @ x / len(y) for x in X])
        A, B = (A-.3*(B.transpose(0,2,1) @ grad+.002*A),
                B-.3*(grad @ A.transpose(0,2,1)+.002*B))
    return np.rint(A*1024).astype(int), np.rint(B*1024).astype(int)


def build():
    rng = np.random.default_rng(674)
    x,y = load_digits(return_X_y=True)
    sets = [rng.permutation(np.where(y%2 == i)[0]) for i in range(2)]
    tr = np.concatenate([s[:500] for s in sets])
    centered = x-x[tr].mean(axis=0)
    _,sv,V = np.linalg.svd(centered[tr], full_matrices=False)
    V *= np.sign(V[np.arange(len(V)),np.abs(V).argmax(axis=1)])[:,None]
    Z = np.rint(centered @ V[:8].T / sv[:8] * np.sqrt(len(tr))*256).astype(int)
    features = Z.reshape(-1,2,4).transpose(1,0,2)
    X = features/256
    base = np.zeros((2,5,4))
    for _ in range(250):
        pred = sum(h[tr] @ w.T for h,w in zip(X,base))
        p = np.exp(pred-pred.max(axis=1,keepdims=True))
        p /= p.sum(axis=1,keepdims=True)
        p[np.arange(len(tr)),y[tr]//2] -= 1
        base -= .3*(np.stack([p.T @ h[tr]/len(tr) for h in X])+.002*base)
    tasks, solo = [], []
    for s in sets:
        A,B = train(X[:,s[:500]], y[s[:500]]//2, base, rng)
        solo.append((B @ A)/1024**2)
        layers = [dict(A=a.tolist(), B=b.tolist(), scale="1/1048576",
                       G=(h[s[500:628]].T @ h[s[500:628]]).tolist())
                  for a,b,h in zip(A,B,features)]
        blocks = ck.read(dict(tasks=[dict(c=1,t=0,layers=layers)]))[0][0]
        energy = sum(ck.norm2(d,g) for d,g in blocks)
        tasks.append(dict(c=str(energy), t="3/4", layers=layers))
    return dict(tasks=tasks), X, base, solo, [s[628:] for s in sets], y//2


def mean_svd(solo, budget):
    fac = [np.linalg.svd(m, full_matrices=False) for m in np.mean(solo, axis=0)]
    cutoff = sorted([v for _,s,_ in fac for v in s], reverse=True)[budget-1]
    return [(u*(s*(s>=cutoff))) @ a for u,s,a in fac]


def run(save=False):
    start = time.perf_counter()
    data,X,base,solo,hold,y = build()
    train_s = time.perf_counter()-start
    T = solve.numeric(ck.read(data))
    T = [([(d,g/float(ck.number(t["c"]))) for d,g in blocks],0)
         for (blocks,_),t in zip(T,data["tasks"])]
    out = {}

    def score(name, models, duration):
        cal = [float(solve.loss(T,M)[i]) for i,M in enumerate(models)]
        test, acc = [], []
        for i, (s,M) in enumerate(zip(hold,models)):
            test.append(float(sum(np.linalg.norm(h[s]@(m-d).T)**2
                        for h,m,d in zip(X,M,solo[i])) /
                        sum(np.linalg.norm(h[s]@d.T)**2 for h,d in zip(X,solo[i]))))
            pred = sum(h[s]@(w+m).T for h,w,m in zip(X,base,M))
            acc.append(float(np.mean(pred.argmax(axis=1)==y[s])))
        # Include both low-rank branches and the dense base, with precomputed features.
        factors = []
        for M in models:
            pair = []
            for m in M:
                u,s,a = np.linalg.svd(m, full_matrices=False)
                r = int(sum(s>1e-9))
                pair.append(((u[:,:r]*s[:r]),a[:r]))
            factors.append(pair)
        times = []
        for _ in range(15):
            tic = time.perf_counter()
            for s,pair in zip(hold,factors):
                sum(h[s]@w.T + (h[s]@a.T)@b.T for h,w,(b,a) in zip(X,base,pair)).argmax(axis=1)
            times.append((time.perf_counter()-tic)*1e6)
        out[name] = dict(cal=cal, held_error=test, accuracy=acc, merge_s=duration,
                         ranks=[[b.shape[1] for b,_ in f] for f in factors],
                         batch_us=float(np.median(times)))

    score("base", [np.zeros_like(base)]*2, 0)
    score("routed", solo, 0)
    for b in (2,3,4):
        grid = np.linspace(0,1,41)
        def choose(pool):
            return min(pool,key=lambda M:max(solve.loss(T,M)))
        for name, method in [
            ("mean",lambda:mean_svd(solo,b)),
            ("equal",lambda:solve.oracle(T,[.5,.5],b)),
            ("grid",lambda:choose(solve.oracle(T,[w,1-w],b) for w in grid)),
            ("refit",lambda:choose(solve.tune(T,b,r)[1] for r in ck.splits((4,4),b)))]:
            tic = time.perf_counter()
            M = method()
            elapsed = time.perf_counter()-tic
            score(name+str(b),[M]*2,elapsed)
    bounds = {}
    # The first cap was set before seeing outcomes. The others are sensitivity checks.
    for t in ["3/4","4/5","17/20","7/8","9/10"]:
        for task in data["tasks"]:
            task["t"] = t
        tic = time.perf_counter()
        rep = solve.solve(data)
        elapsed = time.perf_counter()-tic
        if save:
            tag = t.replace("/", "-")
            for suffix, obj in [("input",data), ("report",rep)]:
                with open(f"digits-{tag}-{suffix}.json","w",encoding="utf-8") as f:
                    json.dump(obj,f,indent=2)
        bounds[t] = dict(B=rep["result"]["B"], R=rep["result"]["R"], solve_s=elapsed)
        if "merge" in rep["certificate"]:
            M = [np.asarray(ck.mat(b["B"])*ck.mat(b["A"]),float)
                 if b else np.zeros((5,4)) for b in rep["certificate"]["merge"]]
            score("certified"+t, [M]*2, elapsed)
    return dict(samples=list(map(len,hold)), preparation_s=train_s,
                bounds=bounds, scores=out)


if __name__ == "__main__":
    import sys
    print(json.dumps(run("--save" in sys.argv),indent=2))
