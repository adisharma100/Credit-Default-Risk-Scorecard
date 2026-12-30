"""Credit Default Risk Scorecard (Give Me Some Credit).

Usage: python credit_scorecard.py --data cs-training.csv --out outputs
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "SeriousDlqin2yrs"
LATE = ["NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate"]

# Business assumptions (not in the dataset): change to match your policy
LGD = 0.75                      # loss given default
EAD_MULT, EAD_CAP = 3, 25_000   # exposure = min(3 x monthly income, 25,000)
APPROVE_PD, REJECT_PD = 0.05, 0.20
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20  # 600 points = 50:1 good:bad


def clean(df):
    """Row-wise rules only, so nothing leaks between train and test."""
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df.loc[df["age"] < 18, "age"] = np.nan
    # 96 and 98 are codes, not real counts of late payments
    df["LateCodeFlag"] = (df[LATE] >= 96).any(axis=1).astype(int)
    df[LATE] = df[LATE].mask(df[LATE] >= 96)
    # With no usable income, DebtRatio holds a debt amount instead of a ratio
    df.loc[df["MonthlyIncome"].isna() | (df["MonthlyIncome"] <= 1), "DebtRatio"] = np.nan
    return df


def add_features(df):
    df = df.copy()
    df["TotalPastDue"] = df[LATE].sum(axis=1, min_count=1)
    df["IncomePerPerson"] = df["MonthlyIncome"] / (df["NumberOfDependents"].fillna(0) + 1)
    return df


# ---------------- Weight of Evidence / Information Value ----------------
def bin_stats(codes, y):
    g = pd.DataFrame({"bin": codes, "y": y}).groupby("bin")["y"].agg(["count", "sum"])
    g["good"] = g["count"] - g["sum"]
    bad_share = (g["sum"] + 0.5) / (g["sum"].sum() + 0.5 * len(g))
    good_share = (g["good"] + 0.5) / (g["good"].sum() + 0.5 * len(g))
    g["woe"] = np.log(good_share / bad_share)          # positive = safer
    g["iv"] = (good_share - bad_share) * g["woe"]
    return g


def fit_bins(x, y, max_bins=10, min_share=0.03):
    """Quantile bins, merged until large enough and monotonic in default rate."""
    known = x.notna()
    xv, yv = x[known].to_numpy(), y[known].to_numpy()
    edges = list(np.unique(np.quantile(xv, np.linspace(0, 1, max_bins + 1))[1:-1]))
    if len(edges) < 2:                      # mostly-zero counts: split by value
        edges = list(np.unique(xv)[:-1][:5])
    direction = np.sign(pd.Series(xv).corr(pd.Series(yv), method="spearman")) or 1
    while edges:
        codes = np.searchsorted(edges, xv, side="left")
        n = np.bincount(codes, minlength=len(edges) + 1)
        rate = np.bincount(codes, weights=yv, minlength=len(edges) + 1) / np.maximum(n, 1)
        small = np.where(n < min_share * len(x))[0]
        wrong = np.where(np.diff(rate) * direction < 0)[0]
        if len(small):
            i = small[0]
            del edges[min(i, len(edges) - 1)]
        elif len(wrong):
            del edges[wrong[0]]
        else:
            break
    return edges


def to_bins(x, edges):
    codes = np.searchsorted(edges, x.to_numpy(), side="left")
    codes[x.isna().to_numpy()] = -1          # missing gets its own bin
    return pd.Series(codes, index=x.index)


class WoE:
    def fit(self, X, y):
        self.edges, self.tables, self.iv = {}, {}, {}
        for c in X:
            self.edges[c] = fit_bins(X[c], y)
            t = bin_stats(to_bins(X[c], self.edges[c]).to_numpy(), y.to_numpy())
            self.tables[c], self.iv[c] = t, t["iv"].sum()
        return self

    def transform(self, X, cols):
        return pd.DataFrame(
            {c: to_bins(X[c], self.edges[c]).map(self.tables[c]["woe"]).fillna(0) for c in cols},
            index=X.index)

    def label(self, c, b):
        if b == -1:
            return "Missing"
        e = self.edges[c]
        lo = "-inf" if b == 0 else f"{e[b-1]:.4g}"
        hi = "inf" if b == len(e) else f"{e[b]:.4g}"
        return f"({lo}, {hi}]"


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": np.max(tpr - fpr),
            "Brier": brier_score_loss(y, p)}


def band(p):
    return np.select([p < APPROVE_PD, p < REJECT_PD], ["Approve", "Review"], "Reject")


def main(path, out):
    os.makedirs(out, exist_ok=True)
    df = add_features(clean(pd.read_csv(path)))
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

    # WoE + IV, fitted on training data only
    woe = WoE().fit(X_tr, y_tr)
    iv = pd.Series(woe.iv).sort_values(ascending=False)
    iv.rename("IV").to_csv(f"{out}/information_value.csv")

    # Keep IV >= 0.02, drop near-duplicates and wrong-signed coefficients
    cols = [c for c in iv.index if iv[c] >= 0.02]
    corr = woe.transform(X_tr, cols).corr().abs()
    kept = []
    for c in cols:
        if all(corr.loc[c, k] < 0.7 for k in kept):
            kept.append(c)
    while True:
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(woe.transform(X_tr, kept), y_tr)
        bad = [c for c, b in zip(kept, lr.coef_[0]) if b > 0]
        if not bad:
            break
        kept.remove(bad[-1])

    xg = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4,
                           min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                           reg_lambda=5, eval_metric="auc", early_stopping_rounds=100,
                           random_state=SEED, n_jobs=4)
    xg.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    p_lr = lr.predict_proba(woe.transform(X_te, kept))[:, 1]
    p_xg = xg.predict_proba(X_te)[:, 1]
    res = pd.DataFrame({"Logistic (WoE)": metrics(y_te, p_lr), "XGBoost": metrics(y_te, p_xg)}).T
    res.to_csv(f"{out}/model_comparison.csv")

    # Scorecard points from the logistic model
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    base_points = offset - factor * lr.intercept_[0]
    rows = [{"feature": "Base points", "bin": "", "points": round(base_points)}]
    for c, b in zip(kept, lr.coef_[0]):
        for i, r in woe.tables[c].iterrows():
            rows.append({"feature": c, "bin": woe.label(c, i), "count": int(r["count"]),
                         "default_rate": r["sum"] / r["count"], "woe": r["woe"],
                         "points": round(-factor * b * r["woe"])})
    pd.DataFrame(rows).to_csv(f"{out}/scorecard_points.csv", index=False)

    # Bands and expected loss on the test set (scorecard PD)
    income = X_te["MonthlyIncome"].fillna(X_tr["MonthlyIncome"].median())
    port = pd.DataFrame({
        "PD": p_lr, "default": y_te.to_numpy(),
        "score": offset + factor * np.log((1 - p_lr) / p_lr),
        "EAD": np.minimum(EAD_MULT * income.to_numpy(), EAD_CAP),
        "band": band(p_lr)})
    port["expected_loss"] = port["PD"] * LGD * port["EAD"]
    bands = port.groupby("band").agg(applicants=("PD", "size"), avg_PD=("PD", "mean"),
                                     actual_default_rate=("default", "mean"),
                                     min_score=("score", "min"), max_score=("score", "max"),
                                     exposure=("EAD", "sum"), expected_loss=("expected_loss", "sum"))
    bands = bands.reindex(["Approve", "Review", "Reject"])
    bands["share"] = bands["applicants"] / len(port)
    bands["EL_rate"] = bands["expected_loss"] / bands["exposure"]
    bands.to_csv(f"{out}/score_bands.csv")

    # Plots
    plt.figure(figsize=(6, 5))
    for name, p in [("Logistic (WoE)", p_lr), ("XGBoost", p_xg)]:
        f, t, _ = roc_curve(y_te, p)
        plt.plot(f, t, label=f"{name} AUC={roc_auc_score(y_te, p):.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{out}/roc.png", dpi=150); plt.close()

    sample = X_te.sample(3000, random_state=SEED)
    sv = shap.TreeExplainer(xg)(sample)
    shap.summary_plot(sv, sample, show=False)
    plt.tight_layout(); plt.savefig(f"{out}/shap_summary.png", dpi=150); plt.close()
    worst = int(np.argmax(xg.predict_proba(sample)[:, 1]))
    shap.plots.waterfall(sv[worst], show=False)
    plt.tight_layout(); plt.savefig(f"{out}/shap_one_applicant.png", dpi=150); plt.close()

    summary = {"rows": len(df), "default_rate": y.mean(), "features_in_scorecard": kept,
               "test_mean_PD": p_lr.mean(), "test_actual_default_rate": y_te.mean()}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)
    print(iv.round(3), res.round(4), bands.round(4).T, json.dumps(summary, indent=2), sep="\n\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cs-training.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(a.data, a.out)
