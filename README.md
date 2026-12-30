# SSSCV

Spike-and-slab sparse cross-validation for local Gaussian process regression.

SSSCV estimates inverse lengthscales that control both the Gaussian covariance and the nearest-neighbor search. A continuous spike-and-slab prior shrinks weak coordinates during fitting. The simulation workflow selects a spike scale on the training data and prunes the screened variables on a separate validation sample.

This repository accompanies the manuscript *Robust Sparse Learning for Gaussian Processes Based on Cross-Validation Losses* by Yixiao Gong, Tengteng Xu, Riquan Zhang and Weihua Zhao.

## Run the comparison

Use 64-bit Python 3.9.13 in a fresh environment with working HTTPS. The pinned packages target this interpreter. From the extracted repository root, run

```bash
python -m pip install -r requirements.txt
python experiments/run.py
```

If an Anaconda-based environment cannot import `ssl`, use an activated conda environment or a standard 64-bit Python installation with HTTPS support. Keep the pinned package versions.

The default runs **SSSCV, SSVGP and CV** on the same Gaussian sample from Experiment 1 with 300 training rows. It needs no additional files or network access after installation. CV may take a few minutes on a laptop. These are single-replicate checks, distinct from the 100-replicate paper averages.

| Method | FRMSE | FMAE | PRMSE | PMAE | Test signal RMSE |
|---|---:|---:|---:|---:|---:|
| SSSCV | 0.064607 | 0.048150 | 0.217104 | 0.111657 | 0.193563 |
| SSVGP | 0.047462 | 0.034621 | 0.200665 | 0.105486 | 0.174449 |
| CV | 0.091408 | 0.071969 | 0.377461 | 0.150222 | 0.368390 |

For a shorter SSSCV-only demo, run `python demo_ssscv.py`. The reference example selects inputs 1–4 and gives test RMSE 0.295296.

## Reproduce the paper

Run `python experiments/run.py all` for the full study, or edit `STUDY` at the top of [run.py](experiments/run.py) and run the file in an IDE. The full study downloads the two UCI datasets and is computationally expensive. Start with the default example. Restart the same study to reuse completed fits.

For Section 4.4, run `python experiments/run.py matched` for Table 6 or `python experiments/run.py ard` for the training-neighborhood comparison. Both are included in `all`. Set `R = 1` in the runner for a trial. Restore `R = 100` for the paper.

The [reproduction guide](experiments/README.md) maps each table and figure to the relevant command and output. [Reference summaries](experiments/reference.csv) provide numerical targets for comparison. The fitting and scoring code never reads this file.

The [figure sources](experiments/figures/) are optional LaTeX files. The estimator and experiment runner need no LaTeX installation.

## Use your own data

[SSSCV.py](SSSCV.py) contains the estimator. Fit a `Standardizer` on the training set, then transform training, validation and test inputs using the same object. Call `fit` with standardized training and validation arrays. `model.screen` and `model.selected` are zero-based indices. `predict` returns the standardized point prediction. Apply `scale.inv_y` to report errors on the response scale. See [demo_ssscv.py](demo_ssscv.py) for a complete example.

## License

The authors' code is distributed under the [MIT license](LICENSE). The bundled [SSVGP source](experiments/vendor/SSVGP.py) by Dance and Paige retains its [Apache-2.0 license](experiments/vendor/LICENSE). The UCI datasets remain subject to their respective terms.
