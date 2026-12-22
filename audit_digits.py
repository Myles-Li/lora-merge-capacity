"""Rebuild the digits comparison and audit additive decisions using exact arithmetic."""
import argparse
import csv
import json
from pathlib import Path

import solve
from alternatives import unrestricted, restricted
import check as ck
import decisions as dc
import digits_demo as dd
from fit_regions import fit, propose, mix
import numpy as np
import sympy as sp
from sklearn.datasets import load_digits

CAPS = {2: "9/10", 3: "7/8", 4: "17/20"}


def matrix(A):
    # Preserve the binary64 number, without using its printed decimal expansion.
    return sp.Matrix([[sp.Rational(*float(x).as_integer_ratio()) for x in row] for row in A])


def unpack(merge):
    return [ck.mat(d["B"])*ck.mat(d["A"]) if d else sp.zeros(5,4) for d in merge]


def rebuild():
    data,X,base,solo,hold,y = dd.build()
    rng = np.random.default_rng(674)
    labels = load_digits().target
    sets = [rng.permutation(np.flatnonzero(labels%2 == i)) for i in range(2)]
    check = ck.read(data)
    queries = []
    for i,indices in enumerate(sets):
        train,cal,test = np.split(indices,[500,628])
        ck.require(np.array_equal(hold[i],test) and len(set(indices)) == len(indices))
        ck.require(np.array_equal(labels//2,y))
        Z = [sp.Matrix(np.rint(x[cal].T*256).astype(int)) for x in X]
        for l,(D,G) in enumerate(check[i][0]):
            ck.require(Z[l]*Z[l].T == G and matrix(solo[i][l]) == D)
        idx = indices[500:]
        U = [matrix(x[idx].T*256) for x in X]
        B = sum((matrix(w)*u for w,u in zip(base,U)),sp.zeros(5,len(idx)))
        Q = [D*u for (D,_),u in zip(check[i][0],U)]
        scores = B + sum(Q,sp.zeros(*B.shape))
        queries.append((idx,U,B,Q,scores))
    return data,X,base,solo,y,queries


def baselines(data, solo, b):
    tasks = solve.numeric(ck.read(data))
    norm = [([(D,G/float(ck.number(t["c"]))) for D,G in layer],0)
            for (layer,_),t in zip(tasks,data["tasks"])]
    def best(it):
        return min(it,key=lambda M:max(solve.loss(norm,M)))
    return dict(mean=dd.mean_svd(solo,b),
                equal=solve.oracle(norm,[.5,.5],b),
                grid=best(solve.oracle(norm,[w,1-w],b) for w in np.linspace(0,1,41)),
                refit=best(solve.tune(norm,b,r)[1] for r in ck.splits((4,4),b)))


def audit_model(data,X,base,solo,y,queries,models,reference,rows,name):
    out = {}
    tasks = ck.read(data)
    for i,(ids,U,B,Q,S) in enumerate(queries):
        M = models[i]
        errors = [m*x-z for m,x,z in zip(M,U,Q)]
        direct = sum(h[ids]@(w+m).T for h,w,m in zip(X,base,reference[i]))
        teacher = sum(h[ids]@(w+m).T for h,w,m in zip(X,base,solo[i]))
        records = []
        for j,id_ in enumerate(ids):
            r = dc.compare(list(S[:,j]),[list(d[:,j]) for d in errors])
            ck.require(r["old"] == int(teacher[j].argmax()) and r["new"] == int(direct[j].argmax()),
                       "exact replay and original prediction differ")
            row = dict(model=name,task=i,split="cal" if j<128 else "held",
                       id=int(id_),label=int(y[id_]),base=dc.winner(list(B[:,j]))[0],**r)
            records.append(row)
            rows.append(row)
        energy = sum(ck.norm2(m-d,g) for m,(d,g) in zip(M,tasks[i][0]))
        ck.require(energy == sum(r["energy"] for r in records[:128]))
        for split,batch in (("cal",records[:128]),("held",records[128:])):
            ok = [r for r in batch if r["old"]==r["label"]]
            wrong = [r for r in batch if r["old"]!=r["label"]]
            E = sum(r["energy"] for r in batch)
            key = ("even","odd")[i]+"_"+split
            stats = dict(n=len(batch),teacher_ok=len(ok),
                         correct=sum(r["new"]==r["label"] for r in batch),
                         kept=sum(r["new"]==r["label"] for r in ok),
                         lost=sum(r["new"]!=r["label"] for r in ok),
                         fixed=sum(r["new"]==r["label"] for r in wrong),
                         changed=sum(r["old"]!=r["new"] for r in batch),
                         base_lost=sum(r["base"]==r["label"]!=r["new"] for r in batch),
                         base_fixed=sum(r["new"]==r["label"]!=r["base"] for r in batch),
                         ties=sum(r["final_margin"]==0 for r in batch),
                         old_ties=sum(r["margin"]==0 for r in batch),
                         count_only=dc.guaranteed_count([r["margin"] for r in ok],E),
                         batch_energy=str(E),ranks=[m.rank() for m in M])
            for test in ("branch","summed","spread","strict"):
                stats[test] = sum(r[test] for r in ok)
                stats[test+"_all"] = sum(r[test] for r in batch)
            ck.require(stats["correct"] == stats["teacher_ok"]-stats["lost"]+stats["fixed"])
            ck.require(stats["count_only"]<=stats["kept"])
            out[key] = stats
    return out


def uniform(data, package, queries, y, certified_rows, alternatives, counter):
    tasks = ck.read(data)
    live = dc.validate(data,package)
    wildcard = (4,4)
    # The single-task controls and the pooled controls use no rank information.
    plain = [dc.region(tasks,wildcard,propose(tasks,mix(j/20))) for j in range(21)]
    result = dict(splits=[list(r) for r in live])
    for i,(ids,U,B,Q,S) in enumerate(queries):
        rank = [[z.beats(U,B) for z in group] for group in live.values()]
        free = [z.beats(U,B) for z in plain]
        def combine(votes):
            return dc.join(votes,len(ids),5)
        all_splits = combine([group+free for group in rank])
        only_rank = combine(rank)
        one = combine([group[:1] for group in rank])
        pooled = combine([free])
        individual = combine([[free[20 if i==0 else 0]]])
        alts,extra,unknown = unrestricted(tasks,U,B,ids,unpack(package["merge"]),pooled,all_splits)
        inside = restricted(tasks,U,B,ids,unpack(package["merge"]),all_splits,live)
        counter[str(i)] = dict(inside=inside,reversals=alts,extra_weights=extra,unknown=unknown)
        wide = set()
        for j,id_ in enumerate(ids):
            if int(id_) in extra:
                pooled[j] = all_splits[j] = certified_rows[int(id_)]["new"]
            if int(id_) in alts and all_splits[j] is not None:
                alt = alts[int(id_)]
                ck.require(alt["leader"] == all_splits[j])
                N = [ck.mat(m) for m in alt["matrices"]]
                ck.require(sum(m.rank() for m in N) > package["budget"])
                v = B[:,j]+sum((m*u[:,j] for m,u in zip(N,U)),sp.zeros(5,1))
                if max(v)-v[alt["leader"]] > sp.Rational(256,10):
                    wide.add(int(id_))
        for split,ix in (("cal",range(128)),("held",range(128,len(ids)))):
            counts = {k:0 for k in ("n","teacher_ok","single","pooled","first","rank_only","robust",
                                    "preserve","retain","force_loss","force_fix","forced_correct",
                                    "varies","varies_ok","demonstrated","free_fixed","free_varies","free_unknown","rank_needed","wide")}
            for j in ix:
                id_ = int(ids[j])
                r = certified_rows[id_]
                a = dc.winner(list(S[:,j]))[0]
                b = all_splits[j]
                ck.require(all(x is None or x==r["new"] for x in [individual[j],pooled[j],one[j],only_rank[j],b]))
                ck.require(all(x is None or x==b for x in (one[j],only_rank[j],pooled[j])))
                correct = a==int(y[id_])
                disagree = len({pred[id_] for pred in alternatives})>1
                ck.require(not (disagree or id_ in inside) or b is None)
                flags = dict(n=True,teacher_ok=correct,single=correct and individual[j]==a,
                             pooled=correct and pooled[j]==a,first=correct and one[j]==a,
                             rank_only=correct and only_rank[j]==a,robust=b is not None,preserve=b==a,retain=correct and b==a,
                             force_loss=correct and b is not None and b!=a,
                             force_fix=not correct and b==int(y[id_]),forced_correct=b==int(y[id_]),
                             demonstrated=disagree or id_ in inside,varies=disagree,varies_ok=disagree and correct,
                             free_fixed=pooled[j] is not None,free_varies=id_ in alts,
                             free_unknown=id_ in unknown,wide=id_ in wide and correct and b==a,
                             rank_needed=id_ in alts and correct and b==a)
                r.update(wide_reversal=id_ in wide,feasible_flip=disagree or id_ in inside,unrestricted_flip=id_ in alts,robust_class=b,rank_class=only_rank[j],rank_free_class=pooled[j],varies=disagree)
                for k,v in flags.items():
                    counts[k] += int(v)
            ck.require(counts["free_fixed"]+counts["free_varies"]+counts["free_unknown"] == counts["n"])
            ck.require(counts["robust"]+counts["demonstrated"] <= counts["n"])
            result[("even","odd")[i]+"_"+split] = counts
    return result

def audit(directory=None):
    data,X,base,solo,y,queries = rebuild()
    rows,stats,uniforms,packages = [],{},{},{}
    def add(name,M,ref):
        first = len(rows)
        stats[name] = audit_model(data,X,base,solo,y,queries,M,ref,rows,name)
        return {r["id"]:r for r in rows[first:]}
    zero = [sp.zeros(5,4) for _ in range(2)]
    add("base",[zero]*2,[np.zeros_like(base)]*2)
    add("routed",[[matrix(m) for m in op] for op in solo],solo)
    counters = {}
    for b,t in CAPS.items():
        for task in data["tasks"]:
            task["t"]=t
        report = solve.solve(data)
        ck.require(ck.verify(data,report["certificate"]) == report["result"])
        ck.require(report["result"]["R"]==[b,b])
        package = fit(data,report)
        packages[str(b)] = package
        M = unpack(package["merge"])
        name = "certificate"+str(b)
        selected = add(name,[M]*2,[[np.asarray(m,float) for m in M]]*2)
        pool = {name:{i:r["new"] for i,r in selected.items()}}
        for method,ref in baselines(data,solo,b).items():
            # Rationalize factors, never dense products that could gain rank.
            fac = solve.pack(ref,10**8)
            mats = unpack(fac)
            ck.require(sum(m.rank() for m in mats)==b)
            found = add(method+str(b),[mats]*2,[ref]*2)
            if all(sum(ck.norm2(m-d,g) for m,(d,g) in zip(mats,layer))<=s
                   for layer,s in ck.read(data)):
                ck.primal(ck.read(data),fac)
                pool[method] = {i:r["new"] for i,r in found.items()}
        counters[str(b)] = {}
        u = uniform(data,package,queries,y,selected,list(pool.values()),counters[str(b)])
        u["feasible_controls"] = list(pool)
        uniforms[str(b)] = u
    result = dict(uniform=uniforms,methods=stats)
    if directory is not None:
        directory.mkdir(exist_ok=False)
        for f,obj in [("regions",packages),("summary",result),("alternatives",counters)]:
            (directory/(f+".json")).write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
        with (directory/"rows.csv").open("w",newline="",encoding="utf8") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0])+["wide_reversal","feasible_flip","unrestricted_flip","robust_class","rank_class","rank_free_class","varies"])
            writer.writeheader()
            writer.writerows(rows)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--save",type=Path,help="write local derived data to a new directory")
    args = cli.parse_args()
    print(json.dumps(audit(args.save),indent=2))
