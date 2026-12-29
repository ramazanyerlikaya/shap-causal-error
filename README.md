# When Do SHAP Values Mislead Causally?

Code, data and results for the article "When Do SHAP Values Mislead Causally? A Controlled Study of Associational vs. Causal Feature Attributions Under Confounding and Mediation" by Ramazan Yerlikaya.

| Folder | Content |
|---|---|
| `exp/` | code of all experiments, statistics and figures |
| `data/` | sample of the synthetic data, source of the protein-signaling data |
| `res/` | stored results behind every table and figure |
| `figs/` | figures of the article |
| `logs/` | output of the statistics scripts |

## Installation
    python -m venv env && source env/bin/activate     # Python 3.13, on Windows: env\Scripts\activate
    pip install -r requirements.txt

## Usage
    python run_all.py --stats    # statistics, tables and figures from the stored results (about two minutes)
    python run_all.py --quick    # small trial run with 4 models per motif (about 25 minutes on 2 cores)
    python run_all.py            # all experiments at full size (estimated 4-5 hours on 2 cores)

The last two commands stop if `res/` contains result files, so that stored results cannot hide an error. Move the folder first. Number of processes: `JOBS=4 python run_all.py`.

## Source of the tables and figures
| Article | Experiment | Result file | Computed by |
|---|---|---|---|
| Tables 2, 3, 5 | run.py main, extra4.py base | main.csv, base.csv | figures.py, analyze.py, rev2b_stats.py, rev7_stats.py |
| Table 4 | extra2.py hide, extra3.py hide3, extra4.py pick | hide.csv, hide3.csv, pick.csv | rev2b_stats.py, rev3_stats.py, rev7_stats.py |
| Table 6 | extra.py coll | coll.csv | rev2b_stats.py |
| Table 7, Fig. 2 | extra2.py dcheck, extra4.py base | dcheck.csv, direct_total.csv, base.csv | rev2b_stats.py, rev7_stats.py, figures.py |
| Tables 8, 9 | extra.py sign, extra4.py base | sign.csv, base.csv | extra_stats.py, rev7_stats.py |
| Table 10, Fig. 3 | edge_errors.py, extra.py multi | edge_errors.csv, multi.csv, fig3.csv | rev3_stats.py, extra_stats.py, figures.py |
| Table 11 | extra4.py err | err.csv | rev7_stats.py |
| Table 12, Fig. 4 | run.py main | main.csv | analyze.py, figures.py |
| Table 13 | errtypes.py | errtypes.csv | restats.py, rev7_stats.py |
| Table 14 | sachs.py, sachs2.py | sachs.csv, sachs2.csv | rev3_stats.py, rev7_stats.py |
| Fig. 1 | - | - | fig_design.py |
| Fig. 5 | run.py n, sigma, alpha | n.csv, sigma.csv, alpha.csv | analyze.py |
| Text: edge added to a wrong graph | extra4.py addon | addon.csv | rev7_stats.py |
| Text: product term | extra4.py inter | inter.csv | rev7_stats.py |
| Text: PC with a kernel test | extra4.py kci | kci.csv | rev7_stats.py |

`rev6_stats.py` computes the two parts of the TV distance, the ratio of the distances to total and direct effects, and the gains and losses of GES.
`Graf_hatasi_deneyi.ipynb` is a commented Colab version of the single-edge experiment (in Turkish). `edge_errors.py` runs the same code at full size.

## Comparison with gCastle
`exp/check_notears.py` compares our `notears()` with the `Notears` class of gCastle 1.0.4. It needs PyTorch and is therefore not part of `run_all.py`.

    pip install gcastle==1.0.4 torch==2.16.0
    python exp/check_notears.py

36 data sets (first six linear SCMs of each motif, first seed): 32 identical graphs, 0.33 differing edges on average, at most 4. Records: `res/check_notears.csv`.

## Notes on the result files
- Result files above 1 MB are stored as `.csv.gz`. `python run_all.py --stats` unpacks them automatically.
- `empty` is true if a method found no effect at all. The TV distance is then set to 1 by convention. A TV distance of 1 can also occur for a nonzero attribution.
- `members` lists the DAGs used for PC and GES. The complete list for all settings is in `ext.csv`. In the other files it is filled only for rows that were computed with the final version of the code.
- After the last correction of the graph enumeration, the main experiment with n = 1000 was run again completely. For the other settings, only the affected data sets were recomputed.
- Undirected edges are enumerated completely up to 15, which covers all experiments of the article. For larger graphs the code samples orientations.
