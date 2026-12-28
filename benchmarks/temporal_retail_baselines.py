"""Transparent held-out baselines for temporal retail and electricity clustering.

This is a benchmark, NOT a reproduction of a published Hybrid-RL or CM-HRL policy.
All methods get identical batches, persistent customer-hash train/test splits,
the same K, and identical evaluation on held-out customer features.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, time
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

METHODS = ("frozen", "refit", "memory_gate", "always_reuse")
MATCHED_METHODS = (*METHODS, "incremental_minibatch")

def load_batches(directory, count=24, prefix="retail", features=5):
    paths=sorted(Path(directory).glob(f"{prefix}_*.npz"))[:count]
    if len(paths)!=count: raise ValueError(f"Need {count} monthly files, found {len(paths)}")
    for path in paths:
        with np.load(path,allow_pickle=False) as payload:
            x=payload["X"].astype(np.float64)
            ids=payload["customer_ids"].astype(str)
        if x.ndim!=2 or x.shape[1]!=features or not np.isfinite(x).all():
            raise ValueError(f"Invalid batch: {path}")
        if len(ids)!=len(set(ids)): raise ValueError("Duplicate customer ID")
        yield path.stem.removeprefix(prefix+"_"),x,ids

def split_customers(ids,seed,fraction=.3):
    # A customer retains the same split assignment across every month.
    h=np.array([int.from_bytes(hashlib.sha256((str(seed)+":"+v).encode()).digest()[:8],"big")/2**64 for v in ids])
    train=np.flatnonzero(h>=fraction); test=np.flatnonzero(h<fraction)
    if min(len(train),len(test))<12: raise ValueError("Too few customers in split")
    return train,test

def assign(x,centers):
    return np.argmin(((x[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1)

def scores(x,labels):
    if not 1<len(np.unique(labels))<len(x): return float("nan"),float("nan")
    return float(silhouette_score(x,labels)),float(davies_bouldin_score(x,labels))

def run_method(batches, method, seed, k=3, development_months=12, *, matched_cap=None):
    supported = METHODS if matched_cap is None else MATCHED_METHODS
    if method not in supported:
        raise ValueError(method)
    if matched_cap is not None:
        from adaptiveclusterlab.data.partitions import stable_split_indices

    frozen=last=None; prev={}; rows=[]
    incremental = MiniBatchKMeans(n_clusters=k, n_init=10, random_state=seed)
    for index,(month,x,ids) in enumerate(batches):
        if matched_cap is None:
            tr, te = split_customers(ids, seed)
            gate_indices = tr
        else:
            tr, gate_indices, te = stable_split_indices(ids, seed, matched_cap)
            x = x.astype(np.float32, copy=False)
        xtr=x[tr]; xte=x[te]
        start=time.perf_counter()
        fit_calls=0; candidate=0; accepted=0
        if method == "incremental_minibatch":
            incremental.partial_fit(xtr)
            centers = incremental.cluster_centers_.copy()
            decision = "initial_partial_fit" if index == 0 else "partial_fit"
        elif frozen is None:
            model=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(xtr)
            centers=model.cluster_centers_.copy()
            frozen=centers.copy();last=centers.copy()
            fit_calls=1;decision="initial_fit"
        elif method=="frozen":
            centers=frozen.copy();decision="frozen"
        elif method=="always_reuse":
            centers=last.copy();candidate=1;accepted=1;decision="reuse"
        elif method=="refit":
            model=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(xtr)
            centers=model.cluster_centers_.copy()
            fit_calls=1;decision="refit"
        else:
            model=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(xtr)
            fresh=model.cluster_centers_.copy()
            fit_calls=1;candidate=1
            # Legacy baselines select on train. Matched baselines use the
            # controller's validation cohort and keep test observations held out.
            x_gate = x[gate_indices]
            fresh_sil,_=scores(x_gate,assign(x_gate,fresh))
            old_sil,_=scores(x_gate,assign(x_gate,last))
            if np.isfinite(old_sil) and old_sil>fresh_sil:
                centers=last.copy();accepted=1;decision="reuse"
            else:
                centers=fresh;decision="refit"
        fit_seconds=time.perf_counter()-start
        sil,dbi=scores(xte,assign(xte,centers))
        # Keep historical all-entity ARI; the matched variant tracks test IDs.
        ari_features, ari_ids = (x, ids) if matched_cap is None else (xte, ids[te])
        labels=assign(ari_features,centers)
        cur=dict(zip(ari_ids,labels))
        overlap=sorted(prev.keys() & cur.keys())
        ari=(float(adjusted_rand_score([prev[i] for i in overlap],[cur[i] for i in overlap]))
             if len(overlap)>=max(12,3*k) else float("nan"))
        prev=cur
        if method in ("refit","memory_gate"): last=centers.copy()
        row = dict(month=month,month_index=index,phase="evaluation" if index>=development_months else "development",
            method=method,k=k,seed=seed,n_train=len(tr),n_test=len(te),
            silhouette=sil,dbi=dbi,temporal_ari=ari,overlapping_customers=len(overlap),
            fitting_and_gate_seconds=fit_seconds,kmeans_fit_calls=fit_calls,
            memory_candidate=candidate,memory_accepted=accepted,decision=decision)
        if matched_cap is not None:
            row["n_validation"] = len(gate_indices)
            row["minibatch_partial_fit_calls"] = int(method == "incremental_minibatch")
        rows.append(row)
    return rows

def paired_comparison(controller_rows, baseline_rows):
    """Compare scores on the shared seed and batch and report validity."""
    policies = defaultdict(dict)
    for row in controller_rows:
        key = (int(row["seed"]), row["month"])
        group = policies[row["method"]]
        if key in group:
            raise ValueError(f"Duplicate controller result for {row['method']}, {key}")
        group[key] = row

    baselines = defaultdict(dict)
    for row in baseline_rows:
        if row["phase"] != "evaluation":
            continue
        key = (int(row["seed"]), row["month"])
        group = baselines[row["method"], row["k"]]
        if key in group:
            raise ValueError(f"Duplicate baseline result for {row['method']}, K={row['k']}, {key}")
        group[key] = row

    if not policies or not baselines:
        raise ValueError("Both controller and baseline evaluation rows are required")

    output = []
    for policy, observed in sorted(policies.items()):
        for (method, k), reference in sorted(baselines.items()):
            if observed.keys() != reference.keys():
                raise ValueError(f"Evaluation cases differ for {policy} and {method} K={k}")
            for key in observed:
                for field in ("n_train", "n_validation", "n_test"):
                    if int(observed[key][field]) != int(reference[key][field]):
                        raise ValueError(f"Partition sizes differ for {field} at {key}")
            for name, field in (("silhouette", "test_silhouette_valid"), ("dbi", "test_dbi")):
                scores = [
                    (float(observed[key][field]), float(reference[key][name]))
                    for key in sorted(observed)
                ]
                pairs = [(a, b) for a, b in scores if math.isfinite(a) and math.isfinite(b)]
                output.append(dict(
                    controller=policy, baseline=method, baseline_k=k, metric=name,
                    cases=len(scores), paired_valid=len(pairs),
                    controller_invalid=sum(not math.isfinite(a) for a, _ in scores),
                    baseline_invalid=sum(not math.isfinite(b) for _, b in scores),
                    controller_mean=float(np.mean([a for a, _ in pairs])) if pairs else None,
                    baseline_mean=float(np.mean([b for _, b in pairs])) if pairs else None,
                    controller_minus_baseline=float(np.mean([a - b for a, b in pairs]))
                    if pairs else None,
                ))
    return output


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batch-dir",default="results/retail_ii")
    p.add_argument("--output",default="results/retail_ii/temporal_baselines.csv")
    p.add_argument("--months",type=int,default=24)
    p.add_argument("--development-months",type=int,default=12)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--ks",type=int,nargs="+",default=[3,5])
    p.add_argument("--prefix", choices=("retail", "electricity", "damadics"), default="retail")
    p.add_argument("--features", type=int, choices=(5, 32, 34), default=None)
    p.add_argument("--matched-cap", type=int,
                   help="Use the controller's train/validation/test partitions and cap")
    p.add_argument("--controller-evaluation", type=Path,
                   help="Write paired comparisons with the controller's evaluation CSV")
    a=p.parse_args()
    if a.matched_cap is not None and a.matched_cap < 16:
        p.error("--matched-cap must be at least 16")
    if a.prefix == "damadics" and a.matched_cap is None:
        p.error("Use damadics_baselines.py for the historical Table 2 experiment")
    if a.controller_evaluation and a.matched_cap is None:
        p.error("--controller-evaluation requires --matched-cap")
    expected = a.features or {"retail": 5, "electricity": 34, "damadics": 32}[a.prefix]
    data=list(load_batches(a.batch_dir,a.months,prefix=a.prefix,features=expected))
    all_rows=[]
    methods = METHODS if a.matched_cap is None else MATCHED_METHODS
    for k in a.ks:
        for seed in a.seeds:
            for method in methods:
                all_rows.extend(run_method(data, method, seed, k, a.development_months,
                                           matched_cap=a.matched_cap))
                print("Completed",method,"K",k,"seed",seed,flush=True)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        w.writeheader();w.writerows(all_rows)
    if a.controller_evaluation:
        with a.controller_evaluation.open(encoding="utf-8", newline="") as f:
            paired = paired_comparison(csv.DictReader(f), all_rows)
        comparison_path = path.with_name("matched_comparison.csv")
        with comparison_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
        print(comparison_path)
    for method in methods:
        sub=[r for r in all_rows if r["method"]==method and r["phase"]=="evaluation"]
        print(json.dumps(dict(method=method,n=len(sub),
            silhouette=float(np.nanmean([x["silhouette"] for x in sub])),
            dbi=float(np.nanmean([x["dbi"] for x in sub])),
            temporal_ari=float(np.nanmean([x["temporal_ari"] for x in sub])),
            fitting_and_gate_seconds=sum(x["fitting_and_gate_seconds"] for x in sub),
            kmeans_fit_calls=sum(x["kmeans_fit_calls"] for x in sub),
            memory_accepted=sum(x["memory_accepted"] for x in sub))),flush=True)
    print(path)

if __name__=="__main__": main()
