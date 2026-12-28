"""Simple invariants for fair temporal baseline methods."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from temporal_retail_baselines import assign, paired_comparison, run_method, split_customers
from adaptiveclusterlab.data.partitions import stable_split_indices

def synthetic():
    r=np.random.default_rng(9)
    ids=np.array([str(i) for i in range(120)])
    return [
        ("2010-01",np.concatenate([r.normal(-1,0.4,(60,5)),r.normal(1,0.4,(60,5))]),ids),
        ("2010-02",np.concatenate([r.normal(-0.8,0.4,(60,5)),r.normal(1.2,0.4,(60,5))]),ids)
    ]

def test_customer_splits_are_stable():
    ids=np.array([str(i) for i in range(120)])
    tr,te=split_customers(ids,42)
    _,rev_te=split_customers(ids[::-1],42)
    assert set(ids[te])==set(ids[::-1][rev_te])
    assert not(set(ids[tr])&set(ids[te]))


def test_matched_incremental_baseline_uses_controller_partitions():
    batches = synthetic()
    rows = run_method(batches, "incremental_minibatch", 42, k=3,
                      development_months=1, matched_cap=20)
    train, validation, test = stable_split_indices(batches[1][2], 42, 20)
    observed = rows[1]
    assert (observed["n_train"], observed["n_validation"], observed["n_test"]) == (
        len(train), len(validation), len(test))
    assert observed["decision"] == "partial_fit"
    assert observed["kmeans_fit_calls"] == 0
    assert observed["minibatch_partial_fit_calls"] == 1


def test_paired_comparison_counts_single_cluster_outputs():
    baseline = dict(seed=42, month="01", phase="evaluation", method="refit", k=3,
                    n_train=40, n_validation=24, n_test=22, silhouette=0.4, dbi=1.2)
    controller = dict(seed="42", month="01", method="q_learning_covered", n_train="40",
                      n_validation="24", n_test="22", test_silhouette_valid="nan", test_dbi="nan")
    report = paired_comparison([controller], [baseline])
    assert len(report) == 2
    assert all(row["cases"] == 1 and row["paired_valid"] == 0 for row in report)
    assert all(row["controller_invalid"] == 1 and row["baseline_invalid"] == 0 for row in report)

def test_methods_and_fit_accounting():
    b=synthetic()
    for method in ("frozen","refit","always_reuse","memory_gate"):
        r=run_method(b,method,42,3,development_months=1)
        assert len(r)==2
        assert np.isfinite(r[1]["silhouette"])
        if method in ("frozen","always_reuse"):
            assert r[1]["kmeans_fit_calls"]==0
        else:
            assert r[1]["kmeans_fit_calls"]==1

def test_nearest_center_assignment():
    x=np.array([[0.1,0.1],[4.9,4.9]])
    assert assign(x,np.array([[0.,0.],[5.,5.]])).tolist()==[0,1]
