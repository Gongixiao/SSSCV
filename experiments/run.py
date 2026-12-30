"""Choose a study and press Run. Default: one matched three-method comparison from Experiment 1."""
STUDY = "example"  # example, main, contamination, dimension, matched, ard, sensitivity, efficiency, real, all
R = 100  # repetitions per simulation design (example always uses 1)
R_REAL = 10
R_TIME = 10
METHODS = ("SSSCV", "SSVGP", "CV")  # choose ("SSSCV",) for a single method
DATASETS = ("Communities", "UJIIndoorLoc")

import os
import sys
from pathlib import Path
import hashlib
import json

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path[:0] = [str(HOME), str(ROOT)]
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import simulations as sim
import real_data
from summarize import summarize


def jobs(study, plans):
    if study == "real":
        for name in DATASETS:
            first = {"Communities": 750001, "UJIIndoorLoc": 2026}[name]
            for seed in range(first, first + R_REAL):
                yield name, seed, None
        return
    if study in ("matched", "ard"):
        cases = sim.MATCHED if study == "matched" else sim.ARD
        sizes = {c: 500 if c in ("E1G", "E1t", "E2G") else 300 for c in cases}
        plans = plans[plans.study.isin(["main", "contamination"]) & (plans.n == plans.case.map(sizes))]
        if len(plans) != 6 or set(plans.case) != set(cases):
            raise ValueError("Section 4.4 requires six distinct source designs.")
    elif study in ("sensitivity", "example"):
        plans = plans.query("study=='main' and case=='E1G' and n==300")
    else:
        plans = plans[plans.study == study]
    count = {"efficiency": R_TIME, "example": 1}.get(study, R)
    first = 978001 if study == "efficiency" else 538001
    for seed in range(first, first + count):
        for row in plans.itertuples():
            yield row.case, seed, row
            if study == "matched":
                yield row.case, seed, row._replace(study="matched")


def run(study):
    plans = pd.read_csv(HOME / "designs.csv")
    methods = ("SSSCV",) if study == "sensitivity" else METHODS
    if not methods or not set(methods) <= {"CV", "SSVGP", "SSSCV"}:
        raise ValueError("Unknown method.")
    if "CV" in methods or "SSVGP" in methods:
        import baselines

    if study == "ard":
        methods = ("SSSCV", "Frozen", "Euclid")
    todo = list(jobs(study, plans))
    if not todo:
        raise ValueError("Unknown study or no repetitions requested.")
    # Isolate checkpoints after input or software changes. Increasing R reuses earlier fits.
    sig = hashlib.sha256()
    paths = [
        ROOT / "SSSCV.py",
        HOME / "designs.csv",
        HOME / "vendor" / "SSVGP.py",
        ROOT / "requirements.txt",
        HOME / "simulations.py",
        HOME / "baselines.py",
        HOME / "loo.py",
        HOME / "real_data.py",
    ]
    if study == "real":
        paths.append(real_data.DATA / "community_test.csv")
        for name in sorted(DATASETS):
            paths.extend(real_data.DATA / key for key in real_data.SOURCES[name][1])
    for f in paths:
        if f.is_file():
            sig.update(f.read_bytes())
    folder = ROOT / "OUT" / study / sig.hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    result = []
    for i, (case, seed, plan) in enumerate(todo, 1):
        d = None
        # Reuse the identical main/contamination fits, including when run standalone.
        gaussian = study == "matched" and plan.study == "matched"
        for method in methods:
            source = study
            if study == "matched" or (study == "ard" and method == "SSSCV"):
                source = plan.study
            cache = ROOT / "OUT" / source / folder.name / "checkpoints"
            cache.mkdir(parents=True, exist_ok=True)
            n, p = (plan.n, plan.p) if plan else (0, 0)
            file = cache / f"{case}_{n}_{p}_{seed}_{method}.json"
            design = f"{case} n={n} p={p}" if plan else case
            if study == "matched":
                design += " Gaussian" if gaussian else " Original"
            print(
                f"{study} {i}/{len(todo)} {design} {seed} {method}",
                "cached" if file.exists() else "running",
                flush=True,
            )
            if not file.exists():
                if d is None:
                    d = sim.design(plan, seed, gaussian) if plan else real_data.prepare(case, seed)
                common = dict(
                    study=source, case=case, n=len(d["x"]), p=d["x"].shape[1], seed=seed, model=method
                )
                if study == "sensitivity":
                    records = [dict(**common, **r) for r in sim.sensitivity(d, plan, seed)]
                else:
                    if method in ("SSSCV", "Frozen", "Euclid"):
                        output = (
                            sim.ssscv(d, plan, seed, method)
                            if plan
                            else real_data.ssscv(d, seed, cache / file.stem)
                        )
                    else:
                        output = (baselines.cv if method == "CV" else baselines.ssvgp)(d, seed)
                    mu, fit, idx, stats = output
                    values = sim.metrics(d, mu, fit, idx) if plan else real_data.metrics(d, mu)
                    records = [{**common, **stats, **values}]
                temp = file.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(records, default=lambda x: x.item(), allow_nan=False), encoding="utf8"
                )
                temp.replace(file)
            for record in json.loads(file.read_text(encoding="utf8")):
                record["study"] = study
                if study == "matched":
                    record.update(noise="Gaussian" if gaussian else "Original", variance=sim.variance(case))
                result.append(record)
    for r in result:
        # Keep the full SSVGP audit trail in the checkpoint only.
        r.pop("ssvgp", None)
        if "path" in r:
            np.savetxt(
                folder / (r["case"] + "_path.csv"),
                r.pop("path"),
                delimiter=",",
                header="t,truth,fit",
                comments="",
            )
    df = pd.DataFrame(result)
    df.to_csv(folder / "runs.csv", index=False)
    summarize(folder)
    if study == "example":
        print(df[["model", "FRMSE", "FMAE", "PRMSE", "PMAE", "test_f", "nll"]].to_string(index=False))
    print("Saved", folder, flush=True)


if __name__ == "__main__":
    studies = ["main", "contamination", "dimension", "matched", "ard", "sensitivity", "efficiency", "real"]
    requested = sys.argv[1] if len(sys.argv) > 1 else STUDY
    if requested not in studies + ["all", "example"]:
        raise SystemExit("Select one of " + ", ".join(["example", *studies, "all"]))
    if requested in ("real", "all"):
        real_data.ensure_data(DATASETS)
    for study in studies if requested == "all" else [requested]:
        run(study)
