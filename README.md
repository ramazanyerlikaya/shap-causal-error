# When Do SHAP Values Mislead Causally?

Code, data and results for the article "When Do SHAP Values Mislead Causally? A Controlled Study of Associational vs. Causal Feature Attributions Under Confounding and Mediation" by Ramazan Yerlikaya.

| Folder | Content |
|---|---|
| `exp/` | code of all experiments, statistics and figures |
| `data/` | sample of the synthetic data, sources of the light-tunnel and protein-signaling data |
| `res/` | stored results behind every table and figure |
| `figs/` | figures of the article |
| `logs/` | output of the statistics scripts |

## Installation
    python -m venv env && source env/bin/activate     # Python 3.13, on Windows: env\Scripts\activate
    pip install -r requirements.txt

## Usage
    python run_all.py --stats    # statistics, tables and figures from the stored results (about two minutes)
    python run_all.py --quick    # small trial run with 4 models per motif (about 25 minutes on 2 cores)
    python run_all.py            # all experiments at full size (estimated 7-8 hours on 2 cores)

The last two commands stop if `res/` contains result files, so that stored results cannot hide an error. Move the folder first. Number of processes: `JOBS=4 python run_all.py`.

## Source of the tables and figures
| Article | Experiment | Result file | Computed by |
|---|---|---|---|
| Tables 2, 4 | run.py main, extra4.py base | main.csv, base.csv | figures.py, analyze.py, rev2b_stats.py, rev7_stats.py |
| Table 3 | run.py main | main.csv | analyze.py |
| Table 5, Fig. 2 | extra2.py dcheck, extra4.py base | dcheck.csv, direct_total.csv, base.csv | rev2b_stats.py, rev7_stats.py, figures.py |
| Table 6 | extra2.py hide, extra3.py hide3, extra4.py pick | hide.csv, hide3.csv, pick.csv | rev2b_stats.py, rev3_stats.py, rev7_stats.py |
| Table 7 | extra.py coll | coll.csv | rev2b_stats.py |
| Tables 8, 9 | extra.py sign, extra4.py base | sign.csv, base.csv | extra_stats.py, rev7_stats.py |
| Table 10, Fig. 3 | edge_errors.py, extra7.py edges (MAE, regret), extra.py multi | edge_errors.csv, edges_crn.csv, multi.csv, fig3.csv | rev3_stats.py, rev12_stats.py, extra_stats.py, figures.py |
| Table 11 | extra4.py err | err.csv | rev7_stats.py |
| Table 12, Fig. 4 | run.py main | main.csv | analyze.py, rev12_stats.py, figures.py |
| Text: regression on the types of error | errtypes.py | errtypes.csv | restats.py, rev7_stats.py |
| Table 13 | chamber.py (needs the light-tunnel data, see `data/README.md`) | chamber.csv, chamber_checks.csv, chamber_colors.csv, chamber_reverse.csv | rev9_stats.py |
| Text: protein data | sachs.py, sachs2.py | sachs.csv, sachs2.csv | rev3_stats.py, rev7_stats.py |
| Fig. 1 | - | - | fig_design.py |
| Fig. 5 | run.py n, sigma, alpha | n.csv, sigma.csv, alpha.csv | analyze.py |
| Text: edge added to a wrong graph | extra4.py addon | addon.csv | rev7_stats.py |
| Text: two types of interaction | extra4.py inter, extra5.py inter2 | inter.csv, inter2.csv | rev7_stats.py, rev8_stats.py |
| Text: PC with a kernel test | extra4.py kci | kci.csv | rev7_stats.py |
| Text: RESIT | extra5.py resit | resit.csv | rev8_stats.py |
| Text: single DAGs of PC and GES | extra5.py dags | dags.csv | rev8_stats.py |
| Text: refutation tests | refute.py, extra6.py refgcm | refute.csv, refgcm.csv | rev10_stats.py, rev11_stats.py |
| Text: conditional SHAP with a second estimator, regret of RESIT | extra7.py cond, resitreg | cond_check.csv, resit_regret.csv | rev12_stats.py |
| Text: light tunnel with three predictive models | extra7.py tunnel (needs the light-tunnel data) | tunnel_models.csv | rev12_stats.py |
| RESIT rows of Tables 2, 8, 12 | extra5.py resit, extra7.py resitreg | resit.csv, resit_regret.csv | rev13_stats.py |
| Text: mediation without actionable mediators | extra8.py | upstream.csv | rev13_stats.py |
| Text: number of draws, light tunnel against SHAP for splines | extra.py mc, extra7.py tunnel | mc.csv, tunnel_models.csv, chamber.csv | rev13_stats.py |
| Text: edges added into Y, sample size without the collider motif, RESIT tests per motif | extra7.py edges, run.py, extra5.py resit | edges_crn.csv, main.csv, n.csv, resit.csv | rev14_stats.py |
| Text: regret of PC and GES against SHAP, change of the Shapley values after one wrong edge, share of the sensors | extra.py sign, extra4.py err, chamber.py | sign.csv, err.csv, chamber.csv | rev15_stats.py |
| Text: FCI | extra6.py fci | fci.csv | rev11_stats.py |
| Text: second estimate of the light-tunnel effects, linearity | extra6.py truthcheck (needs the light-tunnel data) | truthcheck.csv, tunnel_linear.csv | rev11_stats.py |
| Text: data sets without any effect, types of discovery error, interactions and direct effects | - | main.csv, errtypes.csv, chamber.csv, inter.csv, inter2.csv | rev11_stats.py |
| Text: wrong edges by motif, linear and nonlinear SCMs, number of Shapley draws | - | edge_errors.csv, main.csv, base.csv | rev10_stats.py |

`rev6_stats.py` computes the two parts of the TV distance, the ratio of the distances to total and direct effects, and the gains and losses of GES.
`graph_error_experiment.ipynb` is a commented Colab version of the single-edge experiment. `edge_errors.py` runs the same code at full size.

## Comparison with gCastle
`exp/check_notears.py` compares our `notears()` with the `Notears` class of gCastle 1.0.4. It needs PyTorch and is therefore not part of `run_all.py`.

    pip install gcastle==1.0.4 torch==2.16.0
    python exp/check_notears.py

36 data sets (first six linear SCMs of each motif, first seed): 32 identical graphs, 0.33 differing edges on average, at most 4. Records with the edges of both graphs: `res/check_notears.csv`.

## Comparison with the lingam package
`exp/check_resit.py` compares `resit_graph()` in `extra5.py` with the `RESIT` class of lingam 1.13.0. It reads two files of the unpacked wheel, so the package does not have to be installed.

    pip download --no-deps -d wheel lingam==1.13.0 && unzip -q wheel/lingam-1.13.0-py3-none-any.whl -d wheel/lingam-1.13.0
    python exp/check_resit.py wheel/lingam-1.13.0

36 data sets and two significance levels: all 72 graphs identical. Records: `res/check_resit.csv`.

## Notes on the result files
- Result files above 1 MB are stored as `.csv.gz`. `python run_all.py --stats` unpacks them automatically.
- `empty` is true if a method found no effect at all. The TV distance is then set to 1 by convention. A TV distance of 1 can also occur for a nonzero attribution.
- `members` lists the DAGs used for PC and GES. The complete list for all settings is in `ext.csv`. In the other files it is filled only for rows that were computed with the final version of the code.
- After the last correction of the graph enumeration, the main experiment with n = 1000 was run again completely. For the other settings, only the affected data sets were recomputed.
- Undirected edges are enumerated completely up to 15, which covers all experiments of the article. For larger graphs the code samples orientations.
