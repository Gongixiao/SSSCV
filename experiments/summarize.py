"""Summarize completed runs and compute within-design paired intervals."""
from pathlib import Path
import pandas as pd
from scipy.stats import t


def section44(df, folder):
    """Table 6 and paired averages. The unit for the interval is a seed."""
    matched = df.study.iloc[0] == "matched"
    if matched:
        if "exact" not in df:
            df = df.assign(exact=float("nan"))
        family = df["case"].str.startswith("E").map({True: "t3", False: "mixture"})
        table = df.groupby([family.rename("family"), "noise", "model"])
        table = table.agg(R=("seed", "nunique"), RMSE_f=("test_f", "mean"), Exact_pct=("exact", "mean"))
        table["Exact_pct"] *= 100
        table.to_csv(folder / "table6.csv")
    else:
        df = df.assign(noise="Original")
    metrics = ["test_f", "PRMSE", "PMAE"]
    groups = df.groupby(["noise", "model", "seed"])
    if not groups["case"].nunique().eq(6).all() or not groups.size().eq(6).all():
        raise ValueError("Incomplete set of six designs.")
    means = groups[metrics].mean()
    means.groupby(level=["noise", "model"]).mean().to_csv(folder / "mean6.csv")
    rows = []
    models = sorted(set(df.model) - {"SSSCV"})
    for ref in models if "SSSCV" in set(df.model) else []:
        gap = means.xs(ref, level="model") - means.xs("SSSCV", level="model")
        parts = {"Original": gap.loc["Original"]}
        if matched:
            parts["Gaussian"] = gap.loc["Gaussian"]
            parts["Change"] = parts["Original"] - parts["Gaussian"]
        for label, block in parts.items():
            for metric in metrics:
                d = block[metric]
                if d.isna().any():
                    raise ValueError("Incomplete paired comparison.")
                half = t.ppf(0.975, len(d)-1) * d.sem() if len(d) > 1 else float("nan")
                rows.append([label, ref, metric, len(d), d.mean(), d.mean()-half, d.mean()+half])
    columns = ["noise", "reference", "metric", "R", "difference", "low", "high"]
    pd.DataFrame(rows, columns=columns).to_csv(folder / "paired6.csv", index=False)


def summarize(folder):
    df = pd.read_csv(folder / "runs.csv")
    keys = ["study", "case", "n", "p"]
    if df.study.iloc[0] == "sensitivity":
        keys.append("v0")
    study = df.study.iloc[0]
    if study == "matched":
        keys.append("noise")
    if df.duplicated(keys + ["seed", "model"]).any():
        raise ValueError("Duplicate run.")
    if study in ("matched", "ard"):
        section44(df, folder)
    cols = [
        "FRMSE",
        "FMAE",
        "PRMSE",
        "PMAE",
        "test_f",
        "nll",
        "RMSE",
        "MAE",
        "TPR",
        "FDP",
        "exact",
        "size",
        "screen_size", "screen_exact", "screen_recall", "extra", "missed",
        "radius_q1_rmse", "radius_q2_rmse", "radius_q3_rmse", "radius_q4_rmse",
        "bic",
    ]
    cols = [c for c in cols if c in df]
    g = df.groupby(keys + ["model"])
    summary = g[cols].agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    if "exact" in df:
        summary["exact_count"] = g["exact"].sum(min_count=1)
    for name in ("total", "full_sec", "local_sec"):
        if name in df:
            summary[name + "_median"] = g[name].median()
    if "max_repeat" in df:
        summary["max_repeat"] = g.max_repeat.max()
        summary["near_prior"] = g.near_prior.sum(min_count=1)
        last = df[(df["case"] == "UJIIndoorLoc") & df.seed.between(2028, 2035)]
        if not last.empty:
            last.groupby("model")[["RMSE", "MAE"]].mean().to_csv(folder / "uji_followup.csv")
    summary.to_csv(folder / "summary.csv")
    pairs = []
    for key, group in df.groupby(keys):
        for name in ("PRMSE", "PMAE", "test_f", "nll", "RMSE", "MAE"):
            if name not in group:
                continue
            wide = group.pivot(index="seed", columns="model", values=name)
            if "SSSCV" not in wide:
                continue
            for ref in sorted(set(wide) - {"SSSCV"}):
                delta = (wide[ref] - wide.SSSCV).dropna()
                item = dict(
                    zip(keys, key),
                    reference=ref,
                    metric=name,
                    R=len(delta),
                    difference=delta.mean(),
                    wins=(delta > 0).sum(),
                )
                if len(delta) > 1 and key[0] != "real":
                    half = t.ppf(0.975, len(delta) - 1) * delta.sem()
                    item.update(low=delta.mean() - half, high=delta.mean() + half)
                pairs.append(item)
    paired = folder / "paired.csv"
    if pairs:
        pd.DataFrame(pairs).to_csv(paired, index=False)
    elif paired.exists():
        paired.unlink()


if __name__ == "__main__":
    home = Path(__file__).resolve().parent
    out = home.parent / "OUT"
    files = list(out.glob("*/*/runs.csv"))
    if not files:
        print("No completed studies yet.")
    for f in files:
        summarize(f.parent)
        print("Updated", f.parent)
