"""
dmv_lib.py  -  Shared helper library for the DMV assignment


Every function prints its findings to the console (so the output can be pasted into the report)
and saves any chart as a high-resolution PNG (200 dpi) into the output folder set by set_outdir().

Sections
  1. Utilities & plotting style (Tufte-style: minimal ink, no chart-junk)
  2. Data exploration & veracity audit
  3. Preprocessing  : imputation, outliers, binning, redundancy, leakage-free pipelines
  4. Reduction      : PCA, Haar wavelet, regression / k-Means / stratified numerosity reduction,
                      normalisation, supervised discretisation
  5. Visualisation  : distributions, ANOVA, correlation heat-map
"""
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.impute import KNNImputer, SimpleImputer
from scipy import stats
import matplotlib.pyplot as plt
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")
pd.set_option("display.width", 118)
pd.set_option("display.max_columns", 30)

# ----------------------------------------------------------------------------------------------
# 1. UTILITIES & STYLE
# ----------------------------------------------------------------------------------------------
INK, GREY, LIGHT = "#2b2b2b", "#8c8c8c", "#d9d9d9"
BLUE, RED, GREEN, ORANGE = "#3b6ea5", "#c0392b", "#4f8f6b", "#d98a2b"
PALETTE = [BLUE, RED, GREEN, ORANGE, "#7b5ea7", "#8c6d46"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": False,
    "figure.dpi": 100, "savefig.dpi": 200, "legend.frameon": False,
})

_OUT = {"dir": "."}


def set_outdir(path):
    os.makedirs(path, exist_ok=True)
    _OUT["dir"] = path


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(_OUT["dir"], name), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"   [chart saved] {name}")


def banner(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def sub(title):
    print("\n--- " + title + " " + "-" * max(1, 92 - len(title)))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ----------------------------------------------------------------------------------------------
# 2. EXPLORATION & VERACITY AUDIT
# ----------------------------------------------------------------------------------------------
def audit(df, name, fname):
    """Structure, missingness, duplicates, numeric summary + missing-value chart."""
    sub(f"Veracity audit: {name}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumn types:\n" + df.dtypes.astype(str).to_string())
    miss = df.isna().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    mt = pd.DataFrame({"missing": miss, "missing_%": miss_pct})
    print("\nMissing values (columns with at least one):")
    print(mt[mt.missing > 0].to_string() if (
        mt.missing > 0).any() else "   none")
    print(f"\nExact duplicate rows: {int(df.duplicated().sum())}")
    print("\nNumeric summary:\n" + df.describe().T.round(2).to_string())
    m = mt[mt.missing > 0].sort_values("missing_%")
    if len(m):
        fig, ax = plt.subplots(figsize=(6, 0.4 * len(m) + 1))
        ax.barh(m.index, m["missing_%"], color=GREY, height=0.6)
        for i, v in enumerate(m["missing_%"]):
            ax.text(v + 0.1, i, f"{v:.1f}%", va="center", fontsize=8)
        ax.set_xlabel("% missing")
        ax.set_title(f"Missing values - {name}")
        savefig(fname)
    return mt


# ----------------------------------------------------------------------------------------------
# 3. PREPROCESSING
# ----------------------------------------------------------------------------------------------
def _design(df, predictors):
    X = pd.get_dummies(df[predictors], drop_first=True).astype(float)
    X = X.fillna(X.median())
    return pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=X.columns)


def compare_imputers(df, col, predictors, frac=0.15, seed=0):
    """Hide `frac` of the KNOWN values of `col`, impute them with 4 methods, report RMSE."""
    rng = np.random.RandomState(seed)
    known = df.index[df[col].notna()]
    hide = rng.choice(known, int(frac * len(known)), replace=False)
    truth = df.loc[hide, col]
    Xs = _design(df, predictors)
    y = df[col].copy()
    y.loc[hide] = np.nan
    res = {"Mean": rmse(truth, np.repeat(y.mean(), len(hide))),
           "Median": rmse(truth, np.repeat(y.median(), len(hide)))}
    M = pd.concat([y.rename("__y"), Xs], axis=1)
    knn = pd.Series(KNNImputer(n_neighbors=5).fit_transform(M)
                    [:, 0], index=M.index)
    res["k-NN (k=5)"] = rmse(truth, knn.loc[hide])
    tr = y.notna()
    lr = LinearRegression().fit(Xs[tr], y[tr])
    res["Regression"] = rmse(truth, lr.predict(Xs.loc[hide]))
    out = pd.Series(res).sort_values()
    sub(f"Imputation benchmark for '{col}' (RMSE on {len(hide)} hidden known values; lower = better)")
    print(out.round(3).to_string())
    print(f"=> Best method for '{col}': {out.index[0]}")
    return out


def impute_column(df, col, predictors, method):
    """method in {'mean','median','knn','regression'}; returns a copy with col filled."""
    d = df.copy()
    miss = d[col].isna()
    if method == "mean":
        d.loc[miss, col] = d[col].mean()
    elif method == "median":
        d.loc[miss, col] = d[col].median()
    else:
        Xs = _design(d, predictors)
        if method == "knn":
            M = pd.concat([d[col].rename("__y"), Xs], axis=1)
            d[col] = KNNImputer(n_neighbors=5).fit_transform(M)[:, 0]
        else:
            lr = LinearRegression().fit(Xs[~miss], d.loc[~miss, col])
            d.loc[miss, col] = lr.predict(Xs[miss])
    return d


def detect_outliers(df, cols):
    """Z-score (|z|>3) and Tukey IQR fences (1.5*IQR). Returns {col: (lower, upper)}."""
    rows, fences = [], {}
    for c in cols:
        s = df[c].dropna()
        z = np.abs(stats.zscore(s))
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"column": c, "n": len(s), "|z|>3": int((z > 3).sum()),
                     "outside IQR fences": int(((s < lo) | (s > hi)).sum()),
                     "lower fence": round(lo, 2), "upper fence": round(hi, 2)})
        fences[c] = (lo, hi)
    sub("Outlier detection - Z-score vs Tukey IQR fences")
    print(pd.DataFrame(rows).to_string(index=False))
    return fences


def cap_to_fences(df, fences):
    d = df.copy()
    for c, (lo, hi) in fences.items():
        d[c] = d[c].clip(lower=lo, upper=hi)
    return d


def plot_before_after(before, after, cols, fname, title):
    fig, axes = plt.subplots(2, len(cols), figsize=(3 * len(cols), 4.2))
    for j, c in enumerate(cols):
        for i, (d, lab) in enumerate([(before, "before"), (after, "after capping")]):
            ax = axes[i, j]
            ax.boxplot(d[c].dropna(), vert=False, widths=0.6, flierprops=dict(marker=".", markersize=3, markeredgecolor=RED),
                       medianprops=dict(color=INK), boxprops=dict(color=GREY), whiskerprops=dict(color=GREY), capprops=dict(color=GREY))
            ax.set_yticks([])
            ax.set_title(f"{c} ({lab})", fontsize=8)
    fig.suptitle(title, fontweight="bold", fontsize=10)
    savefig(fname)


def bin_smooth(s, nbins, fname, label):
    """Noise smoothing by equal-depth (equal-frequency) binning with bin-mean replacement."""
    s = s.dropna()
    order = s.sort_values().index
    out = s.copy()
    for b in np.array_split(order, nbins):
        out.loc[b] = s.loc[b].mean()
    sub(f"Smoothing by equal-depth bin means - {label} ({nbins} bins)")
    first = np.array_split(order, nbins)[0][:6]
    print("First bin raw values   :", s.loc[first].round(1).tolist())
    print("First bin smoothed     :", out.loc[first].round(1).tolist())
    print(
        f"Std dev before / after : {s.std():.2f} / {out.std():.2f}   (mean preserved: {s.mean():.2f} vs {out.mean():.2f})")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(np.arange(len(s)), np.sort(s.values),
            color=LIGHT, lw=3, label="raw (sorted)")
    ax.step(np.arange(len(s)), np.sort(out.values),
            color=RED, lw=1.2, label=f"{nbins}-bin smoothed")
    ax.set_xlabel("rank")
    ax.set_ylabel(label)
    ax.set_title(f"Equal-depth bin smoothing: {label}")
    ax.legend()
    savefig(fname)
    return out


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    return chi2, p, dof, float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def redundancy(df, num_cols, cat_cols, corr_thr=0.8):
    """Pearson r for numeric pairs and chi-square (+Cramer's V) for categorical pairs."""
    sub("Redundancy test 1: Pearson correlation (numeric attributes)")
    corr = df[num_cols].corr()
    rows = []
    for i, a in enumerate(num_cols):
        for b in num_cols[i + 1:]:
            ok = df[[a, b]].dropna()
            r, p = stats.pearsonr(ok[a], ok[b])
            rows.append({"pair": f"{a} ~ {b}", "r": round(r, 3), "p-value": f"{p:.1e}",
                         "redundant (|r|>%.1f)" % corr_thr: abs(r) > corr_thr})
    rt = pd.DataFrame(rows).reindex(
        columns=["pair", "r", "p-value", "redundant (|r|>%.1f)" % corr_thr])
    rt = rt.reindex(rt["r"].abs().sort_values(ascending=False).index)
    print(rt.head(10).to_string(index=False))
    sub("Redundancy test 2: Chi-square test of independence (categorical attributes)")
    rows = []
    for i, a in enumerate(cat_cols):
        for b in cat_cols[i + 1:]:
            ok = df[[a, b]].dropna()
            chi2, p, dof, v = cramers_v(ok[a], ok[b])
            rows.append({"pair": f"{a} ~ {b}", "chi2": round(
                chi2, 1), "dof": dof, "p-value": f"{p:.1e}", "Cramer's V": round(v, 3)})
    ct = pd.DataFrame(rows).sort_values("Cramer's V", ascending=False)
    print(ct.head(10).to_string(index=False))
    return corr, ct


def _preprocessor(num_cols, cat_cols):
    num = Pipeline([("impute", KNNImputer(n_neighbors=5)),
                   ("scale", RobustScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def leakage_free_models(df, target, num_cols, cat_cols, fname, seed):
    """Imputer + scaler + encoder live INSIDE the Pipeline, so they are fitted on training folds only."""
    X, y = df[num_cols + cat_cols], df[target]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)
    models = {"Logistic Regression": LogisticRegression(max_iter=1000),
              "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1)}
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    sub(
        f"Leakage-free scikit-learn pipelines  (target = '{target}', train={len(Xtr)}, test={len(Xte)})")
    best, best_auc, res = None, 0, []
    for name, m in models.items():
        pipe = Pipeline(
            [("prep", _preprocessor(num_cols, cat_cols)), ("clf", m)])
        cvs = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc")
        pipe.fit(Xtr, ytr)
        auc = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
        res.append({"model": name, "5-fold CV AUC": f"{cvs.mean():.3f} +/- {cvs.std():.3f}",
                   "hold-out AUC": round(auc, 3)})
        if auc > best_auc:
            best, best_auc, best_name = pipe, auc, name
    print(pd.DataFrame(res).to_string(index=False))
    print(
        f"\nBest model: {best_name}. Classification report on untouched hold-out set:")
    print(classification_report(yte, best.predict(Xte), digits=3))
    rf = Pipeline([("prep", _preprocessor(num_cols, cat_cols)),
                  ("clf", models["Random Forest"])]).fit(Xtr, ytr)
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=[
                    n.split("__")[1] for n in names]).sort_values().tail(10)
    sub("Top-10 Random-Forest feature importances")
    print(imp.sort_values(ascending=False).round(3).to_string())
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.65)
    ax.set_xlabel("importance")
    ax.set_title("What drives the outcome? (Random Forest)")
    savefig(fname)
    return best, imp


def leakage_demo(df, target, leak_col, num_cols, cat_cols, seed):
    """Shows how a target-derived column inflates performance (and why it must be excluded)."""
    sub(f"Leakage demonstration: adding '{leak_col}' (derived from the outcome)")
    out = {}
    for label, nc, cc in [("without leaky column", num_cols, cat_cols),
                          ("WITH leaky column", num_cols + ([leak_col] if leak_col in df.select_dtypes("number") else []),
                           cat_cols + ([leak_col] if leak_col not in df.select_dtypes("number") else []))]:
        X, y = df[nc + cc], df[target]
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=seed)
        pipe = Pipeline([("prep", _preprocessor(nc, cc)),
                        ("clf", LogisticRegression(max_iter=2000))]).fit(Xtr, ytr)
        out[label] = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
        print(f"   hold-out AUC {label:<22}: {out[label]:.3f}")
    print("   => the suspiciously inflated score is the warning sign; the leaky column is dropped from the final model.")


# ----------------------------------------------------------------------------------------------
# 4. DATA REDUCTION & TRANSFORMATION
# ----------------------------------------------------------------------------------------------
def run_pca(df, cols, fname, var_target=0.90):
    X = StandardScaler().fit_transform(df[cols])
    p = PCA().fit(X)
    cum = np.cumsum(p.explained_variance_ratio_)
    k = int(np.searchsorted(cum, var_target) + 1)
    sub(f"PCA dimensionality reduction ({len(cols)} attributes)")
    ev = pd.DataFrame({"PC": [f"PC{i+1}" for i in range(len(cols))], "variance_%": (p.explained_variance_ratio_ * 100).round(2),
                       "cumulative_%": (cum * 100).round(2)})
    print(ev.to_string(index=False))
    print(f"=> {k} of {len(cols)} components retain >= {var_target*100:.0f}% of variance  (reduction {100*(1-k/len(cols)):.0f}%)")
    load = pd.DataFrame(p.components_[:2].T, index=cols, columns=[
                        "PC1", "PC2"]).round(3)
    print("\nLoadings of first two components:\n" + load.to_string())
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    axs[0].bar(range(1, len(cols) + 1),
               p.explained_variance_ratio_ * 100, color=LIGHT)
    axs[0].plot(range(1, len(cols) + 1), cum *
                100, color=RED, marker="o", ms=3)
    axs[0].axhline(var_target * 100, color=GREY, ls=":", lw=0.8)
    axs[0].set_xlabel("component")
    axs[0].set_ylabel("% variance")
    axs[0].set_title("Scree plot & cumulative variance")
    Z = p.transform(X)
    axs[1].scatter(Z[:, 0], Z[:, 1], s=4, alpha=0.35, color=BLUE)
    axs[1].set_xlabel("PC1")
    axs[1].set_ylabel("PC2")
    axs[1].set_title("Records in PC1-PC2 space")
    savefig(fname)
    return Z[:, :k], p


def haar_dwt(x, levels):
    a, coeffs = np.asarray(x, float), []
    for _ in range(levels):
        ev, od = a[0::2], a[1::2]
        coeffs.append((ev - od) / np.sqrt(2))
        a = (ev + od) / np.sqrt(2)
    return a, coeffs


def haar_idwt(a, coeffs):
    for d in reversed(coeffs):
        out = np.empty(a.size * 2)
        out[0::2], out[1::2] = (a + d) / np.sqrt(2), (a - d) / np.sqrt(2)
        a = out
    return a


def wavelet_compress(series, levels, keep, fname, label):
    """Haar DWT; keep only the largest `keep` fraction of coefficients; reconstruct."""
    n = len(series) // (2 ** levels) * (2 ** levels)
    x = np.asarray(series[:n], float)
    a, coeffs = haar_dwt(x, levels)
    flat = np.concatenate([a] + coeffs)
    k = int(keep * len(flat))
    thr = np.sort(np.abs(flat))[-k]
    a2 = np.where(np.abs(a) >= thr, a, 0)
    c2 = [np.where(np.abs(c) >= thr, c, 0) for c in coeffs]
    rec = haar_idwt(a2, c2)
    energy = 1 - np.sum((x - rec) ** 2) / np.sum((x - x.mean()) ** 2)
    sub(f"Haar wavelet transform ({levels} levels) - {label}")
    print(
        f"Original length: {n}   coefficients kept: {k}  ({keep*100:.0f}%)   compression ratio: {n/k:.1f}:1")
    print(
        f"Reconstruction RMSE: {rmse(x, rec):.3f}   variance explained by reconstruction: {energy*100:.1f}%")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(x, color=LIGHT, lw=1, label="original")
    ax.plot(rec, color=RED, lw=1.3,
            label=f"reconstructed from {keep*100:.0f}% of coefficients")
    ax.set_xlabel("day")
    ax.set_ylabel(label)
    ax.set_title("Haar wavelet lossy compression")
    ax.legend(loc="upper left")
    savefig(fname)


def regression_reduction(df, x, y, fname):
    """Parametric numerosity reduction: replace n (x,y) pairs by slope, intercept (+ residual sd)."""
    ok = df[[x, y]].dropna()
    r = stats.linregress(ok[x], ok[y])
    resid = ok[y] - (r.intercept + r.slope * ok[x])
    sub(f"Parametric numerosity reduction: {y} = a + b*{x}")
    print(f"n = {len(ok)} points  ->  3 stored parameters: slope b = {r.slope:.4f}, intercept a = {r.intercept:.4f}, residual sd = {resid.std():.3f}")
    print(
        f"R^2 = {r.rvalue**2:.3f}, p-value = {r.pvalue:.1e}, storage reduction = {2*len(ok)/3:.0f}x")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.scatter(ok[x], ok[y], s=4, alpha=0.3, color=GREY)
    xs = np.linspace(ok[x].min(), ok[x].max(), 50)
    ax.plot(xs, r.intercept + r.slope * xs, color=RED, lw=2)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Regression model replaces {len(ok)} points by 3 numbers")
    savefig(fname)


def kmeans_reduction(df, cols, k, fname, extra=None):
    """Numerosity reduction by clustering: each record is represented by its cluster centroid."""
    X = StandardScaler().fit_transform(df[cols])
    sub(f"Numerosity reduction by k-Means (k = {k})")
    rows = []
    for kk in range(2, 9):
        km = KMeans(kk, n_init=10, random_state=0).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(
            1500, len(X)), random_state=0)
        rows.append({"k": kk, "inertia": round(
            km.inertia_, 1), "silhouette": round(sil, 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    lab = pd.Series(km.labels_, index=df.index, name="cluster")
    prof = df[cols].groupby(lab).mean().round(2)
    prof.insert(0, "size", lab.value_counts().sort_index())
    if extra is not None:
        prof[extra] = df[extra].groupby(lab).mean().round(3)
    print(f"\n{len(df)} records represented by {k} centroids ({len(df)/k:.0f}x reduction). Cluster profiles:")
    print(prof.to_string())
    pcs = PCA(2).fit_transform(X)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for c in range(k):
        m = lab.values == c
        ax.scatter(pcs[m, 0], pcs[m, 1], s=5, alpha=0.4,
                   color=PALETTE[c % 6], label=f"cluster {c}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"k-Means clusters (k={k}) shown in PCA space")
    ax.legend(markerscale=3, fontsize=7)
    savefig(fname)
    return lab, prof


def stratified_sample(df, strata, frac, seed):
    """Stratified sample preserves group proportions; compare with simple random sampling."""
    key = df[strata].astype(str).agg("|".join, axis=1) if isinstance(
        strata, list) else df[strata].astype(str)
    strat = df.groupby(key, group_keys=False).sample(
        frac=frac, random_state=seed)
    srs = df.sample(frac=frac, random_state=seed)
    kS = key.loc[strat.index]
    kR = key.loc[srs.index]
    t = pd.DataFrame({"population_%": key.value_counts(normalize=True) * 100,
                      "stratified_%": kS.value_counts(normalize=True) * 100,
                      "simple_random_%": kR.value_counts(normalize=True) * 100}).round(2).fillna(0)
    t["|strat-pop|"] = (t["stratified_%"] - t["population_%"]).abs().round(2)
    t["|srs-pop|"] = (t["simple_random_%"] - t["population_%"]).abs().round(2)
    sub(f"Stratified sampling ({frac*100:.0f}% of records) on {strata}")
    print(t.to_string())
    print(
        f"Sample size: {len(strat)} of {len(df)}.  Max deviation - stratified: {t['|strat-pop|'].max():.2f} pp,  simple random: {t['|srs-pop|'].max():.2f} pp")
    return strat


def compare_normalisation(s, label, fname):
    s = s.dropna()
    v = s.values.reshape(-1, 1)
    forms = {"raw": s.values, "min-max [0,1]": MinMaxScaler().fit_transform(v).ravel(),
             "z-score": StandardScaler().fit_transform(v).ravel(), "robust (median/IQR)": RobustScaler().fit_transform(v).ravel()}
    rows = []
    for k, a in forms.items():
        q1, q3 = np.percentile(a, [25, 75])
        rows.append({"scaling": k, "min": round(a.min(), 2), "max": round(a.max(), 2), "mean": round(a.mean(), 2),
                     "std": round(a.std(), 2), "IQR": round(q3 - q1, 3), "skew": round(stats.skew(a), 2)})
    sub(f"Outlier-robust normalisation - {label}")
    print(pd.DataFrame(rows).to_string(index=False))
    print("=> Min-max squeezes the bulk of the data into a narrow band when extremes exist (small IQR); robust scaling keeps the bulk spread out.")
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, (k, a) in zip(axs, forms.items()):
        ax.hist(a, bins=40, color=BLUE if k.startswith("robust") else GREY)
        ax.set_title(k, fontsize=8)
        ax.set_yticks([])
    fig.suptitle(
        f"Effect of scaling on '{label}'", fontweight="bold", fontsize=10)
    savefig(fname)


def supervised_bins(x, y, k, fname, label, target_label):
    """Entropy-based supervised discretisation using a decision tree (cut points chosen to separate classes)."""
    ok = pd.concat([x, y], axis=1).dropna()
    t = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=k, min_samples_leaf=max(
        30, int(0.05 * len(ok))), random_state=0)
    t.fit(ok[[x.name]], ok[y.name])
    cuts = sorted(float(c) for c in t.tree_.threshold[t.tree_.feature >= 0])
    edges = [-np.inf] + cuts + [np.inf]
    b = pd.cut(ok[x.name], edges)
    tab = ok.groupby(b, observed=True)[y.name].agg(n="size", rate="mean")
    tab["rate"] = (tab["rate"] * 100).round(1)
    sub(f"Supervised (entropy/decision-tree) discretisation of {label}")
    print(f"Cut points: {[round(c, 1) for c in cuts]}")
    print(tab.rename(columns={"rate": f"{target_label} rate %"}).to_string())
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    names = [str(i) for i in tab.index]
    ax.bar(range(len(tab)), tab["rate"], color=BLUE, width=0.6)
    for i, v in enumerate(tab["rate"]):
        ax.text(i, v + 0.5, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(tab)))
    ax.set_xticklabels(names, fontsize=7, rotation=15)
    ax.set_ylabel(f"{target_label} rate %")
    ax.set_title(f"Class-aware bins of {label}")
    savefig(fname)
    return edges


# ----------------------------------------------------------------------------------------------
# 5. VISUALISATION & HYPOTHESIS TESTING
# ----------------------------------------------------------------------------------------------
def plot_distributions(df, col, group, fname, title):
    """Histogram, ECDF, box and violin plots in a single Tufte-style panel."""
    cats = sorted(df[group].dropna().unique())
    data = [df.loc[df[group] == c, col].dropna().values for c in cats]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    axs[0, 0].hist(df[col].dropna(), bins=40, color=GREY)
    axs[0, 0].set_title("Histogram")
    axs[0, 0].set_xlabel(col)
    for i, (c, d) in enumerate(zip(cats, data)):
        xs = np.sort(d)
        axs[0, 1].step(xs, np.arange(1, len(xs) + 1) / len(xs),
                       color=PALETTE[i % 6], label=str(c))
    axs[0, 1].set_title("ECDF by " + group)
    axs[0, 1].set_xlabel(col)
    axs[0, 1].legend(fontsize=7)
    axs[1, 0].boxplot(data, tick_labels=[str(c) for c in cats], flierprops=dict(marker=".", markersize=2, markeredgecolor=RED),
                      medianprops=dict(color=RED), boxprops=dict(color=GREY), whiskerprops=dict(color=GREY), capprops=dict(color=GREY))
    axs[1, 0].set_title("Box plot by " + group)
    axs[1, 0].tick_params(axis="x", labelsize=7, rotation=15)
    vp = axs[1, 1].violinplot(data, showmedians=True)
    for b in vp["bodies"]:
        b.set_facecolor(BLUE)
        b.set_alpha(0.5)
    axs[1, 1].set_xticks(range(1, len(cats) + 1))
    axs[1, 1].set_xticklabels([str(c) for c in cats], fontsize=7, rotation=15)
    axs[1, 1].set_title("Violin plot by " + group)
    fig.suptitle(title, fontweight="bold")
    savefig(fname)


def one_way_anova(df, value, group, fname, label):
    cats = sorted(df[group].dropna().unique())
    data = [df.loc[df[group] == c, value].dropna().values for c in cats]
    F, p = stats.f_oneway(*data)
    allv = np.concatenate(data)
    gm = allv.mean()
    ssb = sum(len(d) * (d.mean() - gm) ** 2 for d in data)
    sst = ((allv - gm) ** 2).sum()
    lev = stats.levene(*data)
    sub(f"One-Way ANOVA: {value} across {group}")
    print("H0: all group means are equal.   H1: at least one group mean differs.")
    print(pd.DataFrame({"group": cats, "n": [len(d) for d in data], "mean": [round(d.mean(), 2) for d in data],
                        "std": [round(d.std(), 2) for d in data]}).to_string(index=False))
    print(f"F({len(cats)-1}, {len(allv)-len(cats)}) = {F:.2f}, p = {p:.2e},  eta-squared = {ssb/sst:.3f}   Levene p = {lev.pvalue:.3f}")
    print("Decision at alpha = 0.05:",
          "REJECT H0 - group means differ significantly." if p < 0.05 else "FAIL to reject H0.")
    try:
        tk = stats.tukey_hsd(*data)
        pairs = [f"{cats[i]} vs {cats[j]} (p={tk.pvalue[i, j]:.3g})" for i in range(
            len(cats)) for j in range(i + 1, len(cats)) if tk.pvalue[i, j] < 0.05]
        print("Tukey HSD significant pairs:",
              "; ".join(pairs) if pairs else "none")
    except Exception:
        pass
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for i, d in enumerate(data):
        ax.scatter(np.random.normal(i, 0.05, len(d)),
                   d, s=3, alpha=0.18, color=GREY)
        ax.plot([i - 0.25, i + 0.25], [d.mean()] * 2, color=RED, lw=2.5)
        ax.text(i + 0.28, d.mean(), f"{d.mean():.1f}",
                fontsize=8, va="center", color=RED)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([str(c) for c in cats], fontsize=8)
    ax.set_ylabel(label)
    ax.set_title(f"ANOVA: F = {F:.1f}, p = {p:.1e}, eta2 = {ssb/sst:.2f}")
    savefig(fname)
    return F, p


def corr_heatmap(corr, fname, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index, fontsize=7)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(corr.values[i, j]) > 0.5 else INK)
    ax.set_title(title)
    fig.colorbar(im, fraction=0.04)
    for s in ax.spines.values():
        s.set_visible(False)
    savefig(fname)
