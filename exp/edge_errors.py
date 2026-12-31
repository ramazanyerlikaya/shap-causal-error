"""Single-edge error experiment: the code of graph_error_experiment.ipynb at full size. Output: res/edge_errors.csv"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import time, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import numpy as np, pandas as pd, networkx as nx
import shap
from dowhy import gcm
from joblib import Parallel, delayed
from scipy.stats import wilcoxon, friedmanchisquare
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
gcm.config.disable_progress_bars()
print("numpy", np.__version__, "| pandas", pd.__version__, "| shap", shap.__version__)

FAST = False

N_MODEL = int(os.environ.get("N_SCM", 50))     # causal models per motif
N_SEEDS  = 1  if FAST else 3      # data sets per model
N_SAMPLES  = 1000                    # rows per data set
GRID    = 15                      # values given to X (do-operator)
MC      = 200                     # samples drawn for each value

MOTIFS = ["direct", "confounding", "latent", "mediation", "collider", "mixed"]
MOTIF_NAMES = dict(direct="Direct", confounding="Confounding", latent="Latent confounding",
                mediation="Mediation", collider="Collider", mixed="Mixed")
KINDS = ["Removed", "Added", "Reversed"]
COLORS = {"Removed": "#2a6fbb", "Added": "#2f9e77", "Reversed": "#d9622b"}
print(f"{len(MOTIFS)} motifs x {N_MODEL} models x {N_SEEDS} seeds = {len(MOTIFS)*N_MODEL*N_SEEDS} data sets")

FUN = {"lin": lambda x: x, "tanh": lambda x: np.tanh(1.5*x),
       "sq": lambda x: 0.6*x + 0.4*(x**2 - 1), "sin": lambda x: x + 0.6*np.sin(2*x)}

def motif_edges(m, rng):
    "Returns (features, hidden variables, edges). The target is always Y."
    if m == "direct":
        return ["X1","X2","X3","X4","N"], [], [("X1","Y"),("X2","Y"),("X3","Y"),("X4","Y")]
    if m == "confounding":
        return ["C","X1","X2","X3","N"], [], [("C","X1"),("C","X2"),("C","Y"),("X1","Y"),("X3","Y")]
    if m == "latent":
        return ["X1","X2","X3","X4","N"], ["U"], [("U","X1"),("U","X2"),("U","Y"),("X1","Y"),("X3","Y"),("X4","Y")]
    if m == "mediation":
        return ["X1","M1","X2","M2","N"], [], [("X1","M1"),("M1","Y"),("X1","Y"),("X2","M2"),("M2","Y")]
    if m == "collider":
        return ["X1","X2","K","L","N"], [], [("X1","Y"),("X2","Y"),("X1","K"),("Y","K"),("X1","L"),("X2","L")]
    while True:                                     # mixed: random graph
        F = ["X1","X2","X3","X4","X5"]; o = list(rng.permutation(F + ["Y"]))
        e = [(o[i], o[j]) for i in range(6) for j in range(i+1, 6) if rng.random() < 0.45]
        g = nx.DiGraph(e); g.add_nodes_from(F + ["Y"])
        if 2 <= len(nx.ancestors(g, "Y")) <= 4:
            return F, [], [(str(a), str(b)) for a, b in e]

class SCM:
    def __init__(s, motif, idx, nonlinear):
        r = np.random.default_rng([idx, MOTIFS.index(motif), int(nonlinear)])
        s.F, s.H, s.E = motif_edges(motif, r)
        s.g = nx.DiGraph(s.E); s.g.add_nodes_from(s.F + ["Y"] + s.H)
        s.order = list(nx.lexicographical_topological_sort(s.g))
        s.w = {e: r.choice([-1, 1]) * r.uniform(.5, 1.5) for e in s.E}       # edge weights
        kind = ["tanh", "sq", "sin"] if nonlinear else ["lin"]
        s.f = {e: str(r.choice(kind)) for e in s.E}                           # edge functions
        s.noise = str(r.choice(["gauss", "uniform", "laplace"]))
        s.st = {}; s._true_effects(r)

    def _eps(s, n, r):
        if s.noise == "gauss":   return r.normal(size=n)
        if s.noise == "uniform": return r.uniform(-3**.5, 3**.5, n)
        return r.laplace(0, 2**-.5, n)

    def generate(s, eps, do=None, first=False):
        V = {}
        for v in s.order:
            if do and v in do: V[v] = do[v]; continue
            x = sum((s.w[(p, v)] * FUN[s.f[(p, v)]](V[p]) for p in s.g.predecessors(v)), 0) + eps[v]
            if first: s.st[v] = (x.mean(), x.std())
            V[v] = (x - s.st[v][0]) / s.st[v][1]
        return V

    def _true_effects(s, r):
        eps = {v: s._eps(60000, r) for v in s.order}; V = s.generate(eps, first=True)
        q = (np.arange(GRID) + .5) / GRID; m = 4000; s.effect = {}
        for j in s.F:
            if j not in nx.ancestors(s.g, "Y"): s.effect[j] = 0.; continue
            values = np.quantile(V[j], q)
            e2 = {v: np.tile(eps[v][:m], GRID) for v in s.order}
            y = s.generate(e2, do={j: np.repeat(values, m)})["Y"].reshape(GRID, m).mean(1)
            s.effect[j] = float(np.abs(y - y.mean()).mean())

    def sample(s, n, rng_seed):
        r = np.random.default_rng([rng_seed, 777, n]); V = s.generate({v: s._eps(n, r) for v in s.order})
        return pd.DataFrame({k: V[k] for k in s.F + ["Y"]})

    def true_graph(s):
        g = nx.DiGraph([e for e in s.E if e[0] not in s.H]); g.add_nodes_from(s.F + ["Y"]); return g



def spline_regression():
    return gcm.ml.SklearnRegressionModel(make_pipeline(
        StandardScaler(), SplineTransformer(n_knots=5, degree=3, extrapolation="linear"), Ridge(1.)))

def gcm_effects(g, df, F, cache=None):
    "Total effect of every feature on Y, computed as if the given graph were correct."
    result = np.zeros(len(F)); anc = nx.ancestors(g, "Y")
    if not anc: return result
    key = tuple(sorted(e for e in g.edges if e[1] in anc | {"Y"}))      # same result if the part of the graph that affects Y is the same
    if cache is not None and key in cache: return cache[key]
    sub = nx.DiGraph(); sub.add_nodes_from(sorted(anc | {"Y"})); sub.add_edges_from(key)
    M = gcm.StructuralCausalModel(sub)
    for v in sub.nodes:
        M.set_causal_mechanism(v, gcm.AdditiveNoiseModel(spline_regression()) if sub.in_degree(v) else gcm.EmpiricalDistribution())
    gcm.fit(M, df[list(sub.nodes)])
    q = (np.arange(GRID) + .5) / GRID
    for i, j in enumerate(F):
        if j in anc:
            order = iter(np.repeat(np.quantile(df[j], q), MC))               # DoWhy applies the intervention row by row
            Y = gcm.interventional_samples(M, {j: lambda _, it=order: next(it)}, num_samples_to_draw=GRID*MC)["Y"]
            Y = Y.to_numpy().reshape(GRID, MC).mean(1)
            result[i] = np.abs(Y - Y.mean()).mean()
    if cache is not None: cache[key] = result
    return result

def shap_importance(df, test, F, rng_seed):
    X = df[F].to_numpy()
    model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=.08, subsample=.8,
                                      random_state=rng_seed).fit(X, df["Y"].to_numpy())
    background = X[np.random.default_rng(rng_seed).choice(len(X), 100, replace=False)]
    d = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    return np.abs(np.asarray(d.shap_values(test[F].to_numpy()[:200], check_additivity=False))).mean(0)

def tv(found, truth):
    a, t = np.abs(np.asarray(found, float)), np.asarray(truth, float)
    if a.sum() < 1e-12: return 1.0                  # no effect found at all: completely wrong
    return float(.5 * np.abs(a/a.sum() - t/t.sum()).sum())



def single_error_graphs(g):
    "List of (type of error, changed edge, wrong graph)"
    nodes = sorted(g.nodes); graphs = []
    def attempt(kind, edge, h):
        if nx.is_directed_acyclic_graph(h): graphs.append((kind, edge, h))
    for a, b in sorted(g.edges):
        h = g.copy(); h.remove_edge(a, b); attempt("Removed", (a, b), h)
        h = h.copy(); h.add_edge(b, a);    attempt("Reversed", (a, b), h)
    for a in nodes:
        for b in nodes:
            if a != b and not g.has_edge(a, b) and not g.has_edge(b, a):
                h = g.copy(); h.add_edge(a, b); attempt("Added", (a, b), h)
    return graphs



def one_job(motif, idx, seed):
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING); gcm.config.disable_progress_bars()
    s = SCM(motif, idx, idx % 2 == 1); rng_seed = 1000*idx + seed          # even idx: linear, odd idx: nonlinear
    gcm.util.general.set_random_seed(seed)
    df = s.sample(N_SAMPLES, rng_seed); F = s.F; truth = np.array([s.effect[j] for j in F])
    g = s.true_graph(); cache = {}; ref = gcm_effects(g, df, F, cache)
    common = dict(motif=motif, model=idx, seed=seed, tv_true=tv(ref, truth),
                 tv_shap=tv(shap_importance(df, s.sample(1000, rng_seed + 500), F, seed), truth))
    rows = []
    def add(kind, edge, a):
        rows.append({**common, "kind": kind, "edge": f"{edge[0]}->{edge[1]}" if edge else "", "at_y": bool(edge) and "Y" in edge,
                         "tv": tv(a, truth), "delta": float(np.abs(a - ref).sum() / ref.sum())})
    add("No error (repeat)", None, gcm_effects(g, df, F))
    for kind, edge, h in single_error_graphs(g):
        add(kind, edge, gcm_effects(h, df, F, cache))
    return rows


if __name__ == "__main__":
    OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "res", "edge_errors.csv"); os.makedirs(os.path.dirname(OUT), exist_ok=True)
    jobs = [(m, i, k) for k in range(N_SEEDS) for m in MOTIFS for i in range(N_MODEL)]
    t0 = time.time()
    parts = Parallel(n_jobs=int(os.environ.get("JOBS", 2)), verbose=1)(delayed(one_job)(*x) for x in jobs)
    S = pd.DataFrame([r for p in parts for r in p])
    S["extra_tv"] = S["tv"] - S["tv_true"]              # error added by the wrong edge
    S["better_than_shap"] = S["tv"] < S["tv_shap"]
    S.to_csv(OUT, index=False)
    print(f"Done: {(time.time()-t0)/60:.1f} minutes, {len(S)} rows")
    print(S.groupby("kind").size().to_dict())
    if N_MODEL == 50: assert (S.edge != "").sum() == 25671
