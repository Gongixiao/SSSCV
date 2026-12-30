"""Original-scale evaluation, using training data for all preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, special
import SSSCV as gp

DATA = Path(__file__).resolve().parent / "data"


# Each fingerprint covers one original UCI file, before parsing.
SOURCES = {
    "Communities": ("183/communities+and+crime", {
        "communities.data": "09e0b5c07eae24c1efab19b2edee05e160e7f5743b6f31e31eec3d73624da2ea"}),
    "UJIIndoorLoc": ("310/ujiindoorloc", {
        "trainingData.csv": "45ca0128bd12019c976bb4793e407c979c82995d7a5940ab7288620247905168",
        "validationData.csv": "5f90c536648cd657b2c516d20c4e0968d4003279ea6bd5d5d5322d3f1e8905c0"}),
}


def ensure_data(names):
    """Download only missing data. Check file versions and preserve existing files."""
    import hashlib
    from io import BytesIO
    from zipfile import ZipFile

    DATA.mkdir(exist_ok=True)
    for name in names:
        suffix, files = SOURCES[name]
        url = f"https://archive.ics.uci.edu/static/public/{suffix}.zip"
        missing = [key for key in files if not (DATA / key).exists()]
        if missing:
            from urllib.request import urlopen
            print("Fetching", url, flush=True)
            try:
                with urlopen(url, timeout=90) as response, ZipFile(BytesIO(response.read())) as z:
                    for key in missing:
                        payload = z.read(next(m for m in z.namelist() if Path(m).name == key))
                        if hashlib.sha256(payload).hexdigest() != files[key]:
                            raise ValueError(f"Unexpected data version for {key}")
                        (DATA / key).write_bytes(payload)
            except Exception as err:
                raise RuntimeError(f"Could not load {url}. See experiments/README.md for manual setup.") from err
        for key, expected in files.items():
            if hashlib.sha256((DATA / key).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Check the contents and row order of {DATA / key} against {url}.")


def prepare(name, seed):
    rng = np.random.default_rng(seed)
    if name == "Communities":
        frame = pd.read_csv(DATA / "communities.data", header=None, na_values="?")
        X = frame.iloc[:, 5:-1].to_numpy(float)
        Y = frame.iloc[:, -1].to_numpy(float)
        assert X.shape == (1994, 122)
        te = pd.read_csv(DATA / "community_test.csv").row_index.to_numpy(int)
        pool = np.setdiff1d(np.arange(len(Y)), te)
        assert len(pool) == 1338 and len(te) == 656
        order = rng.permutation(pool)
        tr, va = order[:1000], order[1000:]
        keep = np.mean(~np.isfinite(X[tr]), axis=0) <= 0.2
        A, B, C = [X[i][:, keep].copy() for i in (tr, va, te)]
        median = np.nanmedian(A, axis=0)
        for arr in A, B, C:
            r, c = np.where(~np.isfinite(arr))
            arr[r, c] = median[c]
        use = A.std(axis=0) > 1e-12
        A, B, C = [arr[:, use] for arr in (A, B, C)]
        yt, yv = Y[tr], Y[va]
        shift, lam = 0.0, None
    elif name == "UJIIndoorLoc":
        frame = pd.concat(
            [pd.read_csv(DATA / f) for f in ("trainingData.csv", "validationData.csv")],
            ignore_index=True,
        )
        X = frame.filter(regex="^WAP").to_numpy(float)
        assert X.shape == (21048, 520)
        X[X == 100] = -105.0
        Y = frame.LONGITUDE.to_numpy(float)
        tr, va, te = np.split(rng.permutation(len(Y)), [12629, 16839])
        A, B, C = X[tr], X[va], X[te]
        shift = max(1.0, 0.05 * np.ptp(Y[tr])) - Y[tr].min() if Y[tr].min() <= 0 else 0.0
        yt, lam = stats.boxcox(Y[tr] + shift)
        yv = special.boxcox(Y[va] + shift, lam)
    else:
        raise ValueError(name)
    sc = gp.Standardizer(A, yt)
    return dict(
        sc=sc,
        x=sc.x(A),
        y=sc.y(yt),
        xv=sc.x(B),
        yv=sc.y(yv),
        xt=sc.x(C),
        yt=Y[te],
        shift=shift,
        lam=lam,
        signals=A if lam is not None else None,
        split=(tr, va, te),
    )


def cover(X, screen, theta):
    """Greedily cover training rows with at least one sufficiently strong access point."""
    seen = X != -105.0
    mean = np.where(seen, X, 0.0).sum(1) / np.maximum(seen.sum(1), 1)
    mask = seen & (X >= mean[:, None])
    keep = list(screen)
    missing = mask.any(1) & ~mask[:, keep].any(1)
    while missing.any():
        j = mask[missing].sum(0).argmax()
        keep.append(j)
        theta[j] = 1 / np.sqrt(X.shape[1])
        missing &= ~mask[:, j]
    return np.sort(keep)


def ssscv(d, seed, cache):
    x, y = d["x"], d["y"]
    grid = range(32, 145, 16)
    cache.mkdir(parents=True, exist_ok=True)

    def checkpoint(name, compute):
        f = cache / (name + ".npz")
        if not f.exists():
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, **compute())
            tmp.replace(f)
        with np.load(f, allow_pickle=False) as saved:
            return dict(saved)

    curve = checkpoint("pilot", lambda: dict(rmse=gp.pilot_curve(x, y, d["xv"], d["yv"], grid)))
    k = grid[np.argmin(curve["rmse"])]
    # The real-data protocol predicts from the BIC winner's pre-pruning screen.
    models = []
    for i, v in enumerate(gp.SCALES):

        def compute():
            params = vars(gp.fit_scale(x, y, k, v, seed))
            params.pop("selected")
            return params

        params = checkpoint("scale_" + str(i), compute)
        for key in ("tau", "sigma2", "v0", "bic"):
            params[key] = float(params[key])
        models.append(gp.Model(**params))
    z = min(models, key=lambda z: z.bic)
    z.selected = np.sort(z.screen)
    if d["signals"] is not None:
        z.selected = cover(d["signals"], z.screen, z.theta)
    mu = gp.predict(z, x, y, d["xt"], k)
    stats = dict(size=len(z.selected), screen_size=len(z.screen), v0=z.v0, k_train=k, k_pred=k)
    if d["signals"] is None:
        # Community errors by increasing fitted radius, with 164 test rows per group.
        cols = z.selected
        x0, xt, th = x[:, cols], d["xt"][:, cols], z.theta[cols]
        nn = gp.test_neighbor_index(x0, xt, th, k)
        radii = [np.linalg.norm((x0[ix] - q) * th, axis=1).max() for ix, q in zip(nn, xt)]
        err = d["sc"].inv_y(mu) - d["yt"]
        for j, group in enumerate(np.array_split(np.argsort(radii, kind="stable"), 4), 1):
            stats[f"radius_q{j}_rmse"] = np.sqrt(np.mean(err[group]**2))
    return mu, None, z.selected, stats


def metrics(d, mu):
    raw = d["sc"].inv_y(mu)
    if d["lam"] is not None:
        raw = special.inv_boxcox(raw, d["lam"]) - d["shift"]
    if not np.isfinite(raw).all():
        raise ArithmeticError("Invalid inverse prediction. No test rows were dropped.")
    result = dict(RMSE=gp.rmse(raw, d["yt"]), MAE=np.mean(abs(raw - d["yt"])))
    if d["lam"] is not None:
        result["near_prior"] = int(np.sum(np.abs(mu) < 1e-6))
        result["max_repeat"] = int(np.unique(raw.round(6), return_counts=True)[1].max())
    return result
