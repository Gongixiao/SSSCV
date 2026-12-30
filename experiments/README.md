# Reproducing the experiments

Use the [root setup](../README.md) and run commands from the repository root. To run one study, append its name, for example `python experiments/run.py main`. In an IDE, edit the constants at the top of [run.py](run.py) and press Run. A command-line study name overrides `STUDY`.

| Study | Paper | Repetitions | Design |
|---|---|---:|---|
| example | Single-run check | 1 | E1G, n = 300 |
| main | Tables 1, 3, 5 and Figures 1–3 | 100 | Two functions, two error distributions and three sample sizes |
| contamination | Table 2 and Figure 3 | 100 | Four Gaussian mixtures |
| dimension | Table 4 | 100 | Three additional dimensions. Use main E2t at n = 300 for p = 100 |
| matched | Table 6 and Section 4.4 | 100 | Six original designs and six Gaussian controls at the same variances |
| ard | Section 4.4, training neighborhoods | 100 | Updated ARD, fixed initial ARD and Euclidean search in six designs |
| sensitivity | Table 7 and Figure 4 | 100 | E1G at n = 300, eight fixed scales, SSSCV only |
| efficiency | Table 8 | 10 | Four sample sizes, serial execution |
| real | Tables 9 and 10 | 10 | Communities and Crime and UJIIndoorLoc |
| all | Tables 1–10 and figure data | As above | Checks real datasets first, then runs the eight studies |

For a short trial set `R = R_TIME = R_REAL = 1`. Restore 100, 10 and 10 for the paper. Increasing a repetition count reuses completed method–split pairs. To run only one method set, for example, `METHODS = ("CV",)`. Restore the three methods and rerun for paired summaries. Sensitivity always uses SSSCV. The ARD study always runs all three neighborhood rules.

## What each method does

All methods use identical training, validation and test rows, with preprocessing estimated on training data. No comparator receives the SSSCV screen or validation pruning.

- **SSSCV** uses the [paper designs](designs.csv), including test-stream offsets and fixed pilot choices. To regenerate a neighborhood pair, call `simulations.pilot(row)` with a row of the design table from `itertuples()` in the runner. Simulations use the validation-pruned support. Real-data prediction uses the initial screen and, on UJI, the training-only signal coverage rule.
- **SSVGP** uses the bundled [Dance and Paige implementation](vendor/SSVGP.py) from [HWDance/SSVGP](https://github.com/HWDance/SSVGP). The source header identifies the upstream file by SHA-256. Display imports and plot styling were adjusted, and two docstring backslashes were escaped. The numerical routines are unchanged. The [adapter](baselines.py) calls the authors' initialization, fitting, evaluation and prediction routines. Eleven spike settings share the initialization. Averaged PIPs of at least 0.5 define the reported support. Predictions average components over their own nonzero coordinates using 1,000 draws for the weights. Simulation NLL scores that same Gaussian mixture. The SSVGP checkpoint stores the averaged PIPs, model weights and sampled proportions.
- **CV** is an independent implementation of the Gaussian LOO-k method of [Jankowiak and Pleiss](https://arxiv.org/abs/2105.11535). [loo.py](loo.py) uses an ARD Matérn-5/2 kernel and exact CPU neighbor search. Our settings use 400 Adam steps, batches of 128, neighbor updates every 50 steps and a learning rate of 0.03 divided by five each quarter. Each feasible k in 32, 64, 128 and 256 is fitted separately. The largest validation log predictive density determines k. Check the `cv_val_*` columns and `k_train` in `runs.csv`. CV uses all predictors.

## Section 4.4

- `python experiments/run.py matched` pairs E1t (n = 500), E2t (n = 300) and the four mixtures (n = 300) with independent Gaussian errors. Inputs, latent signals and SSSCV neighborhood sizes are held fixed. Gaussian variance is 3 for t errors and (1 − η) × 0.01 + η × s² for mixtures. `table6.csv` gives the two family averages by noise type and method. Exact recovery is a percentage. CV has no selection rule.
- `python experiments/run.py ard` compares updated ARD (SSSCV), the initial ARD distances (Frozen) and unweighted distances (Euclid) for training neighbor search. All use the fitted ARD kernel. Cases are E1G, E1t and E2G at n = 500 plus E2t, M05s3 and M20s5 at n = 300.
- Both commands work independently. With the same code and designs, original fits are shared with `main` and `contamination`. Only Gaussian controls and the two alternative searches need new checkpoints after those studies finish. Older versions with different source signatures use separate output folders.
- `mean6.csv` and `paired6.csv` average the six designs within each replicate before computing means and paired intervals. Original denotes the source designs. Gaussian denotes the matched controls. Change is the comparator-minus-SSSCV gap under the original errors minus that under the Gaussian controls. Intervals require at least two replicates.

## Real data

The runner fetches missing original UCI files and checks SHA-256 fingerprints. For offline use, extract the following files directly into `experiments/data/` without resaving them. Keep [community_test.csv](data/community_test.csv). Restrict `DATASETS` to a one-element tuple if needed.

| Dataset | Files | Split |
|---|---|---|
| [Communities and Crime](https://archive.ics.uci.edu/dataset/183/communities+and+crime) | `communities.data` | 656 fixed test rows indexed from zero, 1,000 training and 338 validation rows |
| [UJIIndoorLoc](https://archive.ics.uci.edu/dataset/310/ujiindoorloc) | `trainingData.csv`, `validationData.csv` | Pool in that order and randomly split into 12,629 training, 4,210 validation and 4,209 test rows |

UJI predicts longitude with a training-based shifted Box–Cox transformation. Errors use the original scale. Invalid inverse predictions stop the run. UJI is expensive, especially SSVGP's dense matrix operations. Use a 64-bit machine with ample free memory. The first two splits were exploratory. `uji_followup.csv` reports the remaining eight when available.

## Reading the results

Each completed study writes to `OUT/<study>/<configuration>/`. Restart the same command after interruption. Completed JSON checkpoints are reused, unfinished fits restart, and real-data SSSCV also saves individual scales. Use separate folders for different environments and avoid concurrent writes. Run `python experiments/summarize.py` to rebuild summaries from completed run tables.

- `runs.csv` contains the individual results. In simulations, FRMSE and FMAE compare training fits with the latent signal. PRMSE and PMAE compare predictions with test responses. `test_f` measures test signal RMSE against the noise-free function. Table 6 uses this quantity, whereas PRMSE compares the same predictions with the noisy responses. The `selected` indices are one-based. The first simulation seed is 538001, or 978001 for timing.
- `summary.csv` gives means, sample SDs and counts. Compare with [reference.csv](reference.csv), derived separately from the archived paper results. Match study, case, n, p, model, `noise` for matched controls and `v0` for sensitivity. Blank reference cells are omitted or inapplicable. For Table 5 multiply mean TPR and mean FDP by 100 to obtain TPR and FDR in percent. Use `exact_count` for complete recovery.
- Table 8 uses median training plus test prediction time. Timings exclude the shared pilot and scoring. The single-pass LOO timings hold parameters fixed. Hardware and software affect elapsed time.
- `paired.csv` reports the comparator minus SSSCV for each error metric. Positive differences favor SSSCV. Simulation intervals are pointwise 95% paired t intervals. Real-data splits overlap, so the file reports descriptive differences and wins.
- Figures 1 and 2 use `E1G_path.csv` and `E2G_path.csv` from the first Gaussian runs at n = 500. Figure 3 uses the paired `test_f` rows for E1t, E2t and the four contamination settings. Figure 4 uses the sensitivity TPR, FDP and mean BIC-type score. The runner produces numerical figure inputs. The [TikZ sources](figures/) contain fixed paper coordinates for the four figures in order (`path_1.tex`, `path_2.tex`, `signal.tex`, `sensitivity.tex`). Compile each with pdfLaTeX from that directory using standalone, TikZ and Times. Compiling the snapshots does not recompute any results or overwrite the run tables.

Floating-point arithmetic and neighbor ties can affect optimization even with fixed seeds. Compare aggregate results rather than expecting bitwise identity. For instance, the original and packaged SSVGP runners both gave PRMSE 1.724215 on a Windows verification run for E2t, n = 300, seed 538001. The archived value was 1.723433. Both selected inputs 1 and 2.
