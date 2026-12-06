"""Reproduce the profile experiments and grouped synthetic predictor checks."""
import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.profile import describe

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "generated"
FEATURES = ("H", "q", "peak", "center", "variance", "TV")
SETS = {"B": 4, "BS": 5, "BSU": 7, "BSO": [0,1,2,3,4,7], "BSUO": 8, "extended": 11}
GRID = (0.0001, 0.001, 0.01, 0.1, 1.0)


def write_rows(name, header, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def family(name, n, k):
    t = np.linspace(0, 1, n)
    spike = np.zeros(n)
    if name in ("left", "middle", "right", "sparse", "two_peaks", "alternating"):
        indices = {"left": [0], "middle": [n // 2], "right": [n - 1],
                   "sparse": [0, n // 2, n - 1], "two_peaks": [n // 4, 3 * n // 4],
                   "alternating": list(range(0, n, 2))}[name]
        spike[indices] = 1
        return spike + (0.005 if name == "two_peaks" else 0)
    return {"uniform": np.ones(n), "up": (0.1 + t)**k,
            "down": (1.1 - t)**k, "periodic": 1.1 + np.cos(6 * np.pi * t),
            "step": 0.1 + (t >= 0.5) * k,
            "smooth": 0.03 + np.exp(-k * (t - 0.5)**2)}[name]


def rank(x):
    _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[inverse]


def collisions(x, block, tolerance):
    z = x[:, block]
    return np.sum(np.triu(np.max(np.abs(z[:, None] - z), axis=2) <= tolerance, 1))


def profile_checks():
    rng = np.random.default_rng(5201)
    names = ("uniform", "up", "down", "left", "middle", "right", "sparse",
             "two_peaks", "alternating", "periodic", "step", "smooth")
    profiles, statistics = [], []
    for name, n, k, scale, noise in itertools.product(names, (5, 9, 17, 33),
                                                       (1, 4), (0.01, 1, 100), (0, 0.001, 0.03)):
        base = family(name, n, k)
        d = scale * np.maximum(0, base + noise * rng.normal(size=n))
        idx = len(profiles)
        profiles.append([idx, name, n, k, scale, noise, json.dumps(d.tolist())])
        statistics.append(describe(d))
    x = np.array(statistics)
    write_rows("profiles.csv", ["id", "family", "length", "k", "scale", "noise", "D"],
               profiles)
    write_rows("features.csv", ["id", *FEATURES], enumerate_rows(x))
    correlation = []
    seen = set()
    unique_profile_rows = []
    for row in profiles:
        if row[4] != 1:
            continue
        d = np.asarray(json.loads(row[-1]))
        key = tuple(np.round(d / d.sum(), 12))
        if key not in seen:
            unique_profile_rows.append(row[0])
            seen.add(key)
    scale_free = x[unique_profile_rows]
    for lo, hi, label in [(0, len(x), "all"), *[(i*72,(i+1)*72,k) for i,k in enumerate(names)]]:
        z = x[lo:hi]
        for kind, a in (("Pearson", z), ("Spearman", np.apply_along_axis(rank, 0, np.round(z, 12)))):
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.corrcoef(a, rowvar=False)
            for i, j in itertools.product(range(6), repeat=2):
                correlation.append((label, kind, FEATURES[i], FEATURES[j], corr[i,j]))
    write_rows("correlations.csv", ["family", "type", "feature_a", "feature_b", "r"], correlation)
    write_rows("collisions.csv", ["feature_set", "tolerance_Linf", "profiles", "pairs", "close_pairs"],
               [(label, tol, len(scale_free), len(scale_free)*(len(scale_free)-1)//2, collisions(scale_free, block, tol))
                for label, block in (("U", [0,1]), ("order", [2,3,4,5]), ("initial", [0,1,2]), ("extended", list(range(6))))
                for tol in (1e-12, 0.01, 0.05)])
    cases = []
    for e in (1e-8, 1e-5, 0.001, 0.01):
        cases.extend([("peak_flip", e, [1+e,0,0,1], [1,0,0,1+e], None, None),
                      ("threshold", e, [0.125-e,0.25,0.25,0.375+e], [0.125+e,0.25,0.25,0.375-e], None, None)])
    for mass in (1e-9,1e-6,1e-3,1):
        for delta in (1e-9,1e-5):
            cases.append(("weak_mass", delta, [mass,0,0,0], [mass,0,0,delta], None, None))
    cases.extend([("split_fixed_coordinates", 0, [1,2,1], [1,1,1,1], [0,0.5,1], [0,0.45,0.55,1]),
                  ("excluded_transition", 0, [1,0,4,0,1], [1,0,0,1], None, [0,0.25,0.75,1]),
                  ("coordinate_compression", 0, [1,2,4], [1,2,4], [0,0.25,1], None),
                  ("length_uniform", 0, [1,1], [1,1,1,1], None, None)])
    write_rows("perturbations.csv", ["case","parameter","raw_before","raw_after","t_before","t_after",
                                    "abs_L1","rel_L1","normalized_L1", *[f"delta_{f}" for f in FEATURES]],
               [perturbation_row(*case) for case in cases])
    examples = [[5,2,9,4,1], [1,4,9,2,5], [2,1,9,5,4], [3,0,8,2,1],
                [1,2,4,6,3,5,7], [1,3,2,6,5,4,7]]
    write_rows("counterexamples.csv", ["D",*FEATURES], [(json.dumps(d), *describe(d)) for d in examples])
    a,b,c = map(describe,examples[:3])
    assert np.allclose(a[:3], b[:3]) and np.allclose(a[:3], c[:3])
    assert not np.isclose(a[3], b[3]) and not np.isclose(a[5], c[5])
    assert np.isclose(describe([0,1,0])[-1], 2) and np.isnan(describe([0,0])).all()
    assert np.allclose(describe(examples[4]),describe(examples[5]))
    assert all(np.allclose(describe(np.array(d)*0.01),describe(d)) for d in examples)
    stability = []
    for name,n,noise in itertools.product(names,(9,33),(1e-5,0.001,0.01)):
        base = family(name,n,4)
        p = base/base.sum()
        for rep in range(30):
            e = rng.normal(size=n)
            disturbed = np.maximum(0,p+noise*e/np.linalg.norm(e,1))
            stability.append((name,n,noise,rep,np.abs(p-disturbed).sum(),
                              np.abs(p-disturbed/disturbed.sum()).sum(),
                              *np.abs(describe(p)-describe(disturbed))))
    write_rows("random_stability.csv",["family","length","requested_raw_L1","rep","actual_raw_L1",
                                      "normalized_L1",*[f"abs_delta_{f}" for f in FEATURES]],stability)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    for i, value in enumerate(examples[:3],1):
        axes[0].plot(np.linspace(0,1,5), np.array(value)/sum(value), "o-", label=f"P{i}")
    axes[0].legend()
    axes[0].set(xlabel="Normalized depth", ylabel="Mass", title="Same entropy, low-share and argmax")
    im = axes[1].imshow(np.corrcoef(scale_free,rowvar=False), vmin=-1, vmax=1, cmap="coolwarm")
    axes[1].set_xticks(range(6),FEATURES,rotation=35)
    axes[1].set_yticks(range(6),FEATURES)
    axes[1].set_title("Pearson, unique normalized profiles")
    fig.colorbar(im,ax=axes[1])
    fig.savefig(OUT/"profiles.png",dpi=150)
    plt.close(fig)


def enumerate_rows(x):
    return [(i,*row) for i,row in enumerate(x)]


def perturbation_row(name, size, a, b, t1, t2):
    a,b = np.array(a),np.array(b)
    raw = np.abs(a-b).sum() if len(a)==len(b) and t1==t2 else float("nan")
    normalized = np.abs(a/a.sum()-b/b.sum()).sum() if np.isfinite(raw) else float("nan")
    return (name,size,json.dumps(a.tolist()),json.dumps(b.tolist()),json.dumps(t1),json.dumps(t2),
            raw,raw/a.sum(),normalized,*(describe(b,t2)-describe(a,t1)))


def pool(rng, n):
    rows = []
    for _ in range(n):
        depth = int(rng.choice([9,17,33]))
        z = rng.uniform(-1,1)
        scale = np.exp(rng.uniform(-1,1))
        base = rng.dirichlet(np.full(depth, rng.uniform(0.25,4)))
        # A confounded ordering: shallow profiles preferentially peak early.
        if rng.random() < 0.85:
            target = {9:1,17:depth//2,33:depth-2}[depth]
            loc = np.argmax(base)
            base[loc],base[target] = base[target],base[loc]
        h,q,peak,mu,v,tv = describe(base)
        for seed in range(3):
            # Training-quality surrogate varies by seed, others are shared in group.
            rows.append([z,depth==17,depth==33,rng.normal(),scale,h,q,peak,mu,v,tv])
    return np.asarray(rows)


def transform(x, mean, scale, nonlinear):
    z = (x-mean)/scale
    return np.column_stack((z,z*z)) if nonlinear else z


def predictions(x, y, train_idx, test_idx, nonlinear, lam):
    tr,te = x[train_idx], x[test_idx]
    mean,scale = tr.mean(axis=0),tr.std(axis=0)
    scale[scale<1e-12] = 1
    a,b = transform(tr,mean,scale,nonlinear),transform(te,mean,scale,nonlinear)
    center = a.mean(axis=0)
    a,b = a-center,b-center
    y = y[train_idx]
    beta = np.linalg.solve(a.T@a/len(a)+lam*np.eye(a.shape[1]),a.T@(y-y.mean())/len(a))
    return y.mean()+b@beta


def fit_tuned(x,y,train,test,folds,nonlinear):
    error = []
    for lam in GRID:
        error.append(np.mean([np.mean(np.abs(y[val]-predictions(x,y,tr,val,nonlinear,lam)))
                              for tr,val in folds]))
    lam = GRID[int(np.argmin(error))]
    return predictions(x,y,train,test,nonlinear,lam),lam


def predictor_checks():
    summaries,observations,splits,strata = [],[],[],[]
    for rep in range(10):
        rng = np.random.default_rng(5250+rep)
        n = 300
        x = pool(rng,n)
        x_by_case = {k:x.copy() for k in "ABCDEFGH"}
        # Set the baseline proxy to signed sqrt(1-H): H is then exactly 1-z².
        sign = np.where(x[:,0]<0,-1.,1.)
        x_by_case["E"][:,0] = sign*np.sqrt(np.maximum(0,1-x[:,5]))
        z,d17,d33,train_quality,s,h,q,peak,mu,v,tv = x.T
        depth_signal = d17+2*d33
        signals = dict(A=3*z+train_quality, B=3*s, C=10*h+2*q, D=8*mu,
                       E=10*(1-x_by_case["E"][:,0]**2), F=35*(mu-0.5)**2,
                       G=3*depth_signal,H=np.zeros(len(x)))
        def indices(groups):
            return (3*np.asarray(groups)[:,None]+np.arange(3)).ravel()
        group_order = rng.permutation(n)
        dev_g,hold_g = group_order[:210],group_order[210:]
        dev,hold = indices(dev_g),indices(hold_g)
        chunks = np.array_split(dev_g,3)
        folds = [(indices(np.concatenate([c for j,c in enumerate(chunks) if i!=j])),indices(vg))
                 for i,vg in enumerate(chunks)]
        for fold,chunk in enumerate(chunks):
            splits.extend((rep,int(group),"development",fold) for group in chunk)
        splits.extend((rep,int(group),"holdout","") for group in hold_g)
        assert not set(dev//3)&set(hold//3)
        assert all(not set(a//3)&set(b//3) and not set(b//3)&set(hold//3) for a,b in folds)
        draws = rng.integers(len(hold_g),size=(1200,len(hold_g)))
        for case,signal in signals.items():
            y = signal+rng.normal(0,0.55,size=len(x))
            design = x_by_case[case]
            for model,nonlinear in (("ridge",False),("quadratic",True)):
                errors = {}
                specs = dict(SETS)
                if case=="G":
                    specs.update({"without_depth_BS":[0,3,4],"without_depth_extended":[0,3,4,5,6,7,8,9,10]})
                for label,cols in specs.items():
                    matrix = design[:,:cols] if isinstance(cols,int) else design[:,cols]
                    pred,lam = fit_tuned(matrix,y,dev,hold,folds,nonlinear)
                    for idx,value in zip(hold,pred):
                        observations.append((rep,case,model,label,idx//3,idx%3,y[idx],value,lam))
                    errors[label] = np.abs(pred-y[hold]).reshape(-1,3).mean(axis=1)
                contrasts = [("profile","B","BSUO"),("shape","BS","BSUO"),("Oplus","BSUO","extended"),
                             ("U","BS","BSU"),("O","BS","BSO"),("O_given_U","BSU","BSUO"),
                             ("U_given_O","BSO","BSUO")]
                if case=="G":
                    contrasts.append(("omitted_depth","without_depth_BS","without_depth_extended"))
                for label,a,b in contrasts:
                    d = errors[a]-errors[b]
                    low,high = np.quantile(d[draws].mean(axis=1),[0.05,0.95])
                    summaries.append((rep,case,model,label,np.mean(errors[a]),np.mean(errors[b]),np.mean(d),low,high))
                    if label in ("shape","Oplus","omitted_depth"):
                        depths = (x[hold[::3],1]*8+x[hold[::3],2]*24+9).astype(int)
                        for depth in (9,17,33):
                            local = d[depths==depth]
                            strata.append((rep,case,model,label,depth,len(local),local.mean()))
    write_rows("predictions.csv",["rep","scenario","predictor","features","config","seed","truth","prediction","lambda"],observations)
    write_rows("contrasts.csv",["rep","scenario","predictor","contrast","mae_base","mae_extended","delta","lo90","hi90"],summaries)
    write_rows("splits.csv",["rep","config","partition","inner_validation_fold"],splits)
    write_rows("within_depth.csv",["rep","scenario","predictor","contrast","depth","groups","delta"],strata)
    aggregate = []
    for key in sorted({tuple(row[1:4]) for row in summaries}):
        s = np.array([row[4:] for row in summaries if tuple(row[1:4])==key])
        aggregate.append((*key, np.mean(s[:,0]),np.mean(s[:,1]),np.mean(s[:,2]),np.std(s[:,2],ddof=1),
                          np.sum(s[:,3]>0),np.sum(s[:,4]<0)))
    write_rows("contrast_summary.csv",["scenario","predictor","contrast","mean_mae_base","mean_mae_extended",
                                       "mean_delta","sd_across_pools","positive_lower_bounds","negative_upper_bounds"],aggregate)
    fig,ax = plt.subplots(figsize=(10,4.6),constrained_layout=True)
    for j,(model,color) in enumerate((("ridge","#315b8b"),("quadratic","#bf613a"))):
        ss=[r for r in aggregate if r[1]==model and r[2]=="shape"]
        ax.bar(np.arange(8)+(j-0.5)*0.34,[r[5] for r in ss],width=.34,
               yerr=[r[6] for r in ss],label=model,color=color,capsize=3)
    ax.axhline(0,color="black",linewidth=.7)
    ax.set_xticks(range(8),list("ABCDEFGH"))
    ax.set(ylabel="Paired MAE improvement",title="Original shape features: mean ± SD across 10 synthetic pools")
    ax.legend()
    fig.savefig(OUT/"predictors.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    profile_checks()
    predictor_checks()
    print(f"Generated and checked synthetic results in {OUT}")
