"""Tek kenar hatası deneyi. Graf_hatasi_deneyi.ipynb ile aynı kod, tam boyutta. Çıktı: res/edge_errors.csv"""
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

HIZLI = False

N_MODEL = int(os.environ.get("N_SCM", 50))     # motif başına kaç farklı nedensel model
TEKRAR  = 1  if HIZLI else 3      # her model için kaç ayrı veri seti
N_VERI  = 1000                    # veri setindeki satır sayısı
GRID    = 15                      # X'e verilen farklı değer sayısı (do işlemi)
MC      = 200                     # her değer için üretilen örnek sayısı

MOTIFLER = ["direct", "confounding", "latent", "mediation", "collider", "mixed"]
MOTIF_TR = dict(direct="Doğrudan", confounding="Karıştırıcı", latent="Gizli karıştırıcı",
                mediation="Aracı", collider="Çarpışan", mixed="Karma")
HATALAR = ["Silme", "Ekleme", "Ters çevirme"]
RENK = {"Silme": "#2a6fbb", "Ekleme": "#2f9e77", "Ters çevirme": "#d9622b"}
print(f"{len(MOTIFLER)} motif x {N_MODEL} model x {TEKRAR} tekrar = {len(MOTIFLER)*N_MODEL*TEKRAR} veri seti")

FUN = {"lin": lambda x: x, "tanh": lambda x: np.tanh(1.5*x),
       "sq": lambda x: 0.6*x + 0.4*(x**2 - 1), "sin": lambda x: x + 0.6*np.sin(2*x)}

def motif_oklari(m, rng):
    "(değişkenler, gizli değişkenler, oklar) döndürür. Hedef her zaman Y."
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
    while True:                                     # karma: rastgele graf
        F = ["X1","X2","X3","X4","X5"]; o = list(rng.permutation(F + ["Y"]))
        e = [(o[i], o[j]) for i in range(6) for j in range(i+1, 6) if rng.random() < 0.45]
        g = nx.DiGraph(e); g.add_nodes_from(F + ["Y"])
        if 2 <= len(nx.ancestors(g, "Y")) <= 4:
            return F, [], [(str(a), str(b)) for a, b in e]

class SCM:
    def __init__(s, motif, no, dogrusal_degil):
        r = np.random.default_rng([no, MOTIFLER.index(motif), int(dogrusal_degil)])
        s.F, s.H, s.E = motif_oklari(motif, r)
        s.g = nx.DiGraph(s.E); s.g.add_nodes_from(s.F + ["Y"] + s.H)
        s.sira = list(nx.lexicographical_topological_sort(s.g))
        s.w = {e: r.choice([-1, 1]) * r.uniform(.5, 1.5) for e in s.E}       # okların gücü
        tur = ["tanh", "sq", "sin"] if dogrusal_degil else ["lin"]
        s.f = {e: str(r.choice(tur)) for e in s.E}                           # okların şekli
        s.gurultu = str(r.choice(["gauss", "uniform", "laplace"]))
        s.st = {}; s._gercek_etki(r)

    def _eps(s, n, r):
        if s.gurultu == "gauss":   return r.normal(size=n)
        if s.gurultu == "uniform": return r.uniform(-3**.5, 3**.5, n)
        return r.laplace(0, 2**-.5, n)

    def uret(s, eps, do=None, ilk=False):
        V = {}
        for v in s.sira:
            if do and v in do: V[v] = do[v]; continue
            x = sum((s.w[(p, v)] * FUN[s.f[(p, v)]](V[p]) for p in s.g.predecessors(v)), 0) + eps[v]
            if ilk: s.st[v] = (x.mean(), x.std())
            V[v] = (x - s.st[v][0]) / s.st[v][1]
        return V

    def _gercek_etki(s, r):
        eps = {v: s._eps(60000, r) for v in s.sira}; V = s.uret(eps, ilk=True)
        q = (np.arange(GRID) + .5) / GRID; m = 4000; s.etki = {}
        for j in s.F:
            if j not in nx.ancestors(s.g, "Y"): s.etki[j] = 0.; continue
            degerler = np.quantile(V[j], q)
            e2 = {v: np.tile(eps[v][:m], GRID) for v in s.sira}
            y = s.uret(e2, do={j: np.repeat(degerler, m)})["Y"].reshape(GRID, m).mean(1)
            s.etki[j] = float(np.abs(y - y.mean()).mean())

    def veri(s, n, tohum):
        r = np.random.default_rng([tohum, 777, n]); V = s.uret({v: s._eps(n, r) for v in s.sira})
        return pd.DataFrame({k: V[k] for k in s.F + ["Y"]})

    def dogru_graf(s):
        g = nx.DiGraph([e for e in s.E if e[0] not in s.H]); g.add_nodes_from(s.F + ["Y"]); return g



def egri():
    return gcm.ml.SklearnRegressionModel(make_pipeline(
        StandardScaler(), SplineTransformer(n_knots=5, degree=3, extrapolation="linear"), Ridge(1.)))

def gcm_etki(g, df, F, onbellek=None):
    "Verilen graf doğruymuş gibi davranıp her değişkenin Y'ye toplam etkisini bulur."
    sonuc = np.zeros(len(F)); ata = nx.ancestors(g, "Y")
    if not ata: return sonuc
    anahtar = tuple(sorted(e for e in g.edges if e[1] in ata | {"Y"}))      # Y'yi etkileyen kısım aynıysa sonuç da aynı
    if onbellek is not None and anahtar in onbellek: return onbellek[anahtar]
    alt = nx.DiGraph(); alt.add_nodes_from(sorted(ata | {"Y"})); alt.add_edges_from(anahtar)
    M = gcm.StructuralCausalModel(alt)
    for v in alt.nodes:
        M.set_causal_mechanism(v, gcm.AdditiveNoiseModel(egri()) if alt.in_degree(v) else gcm.EmpiricalDistribution())
    gcm.fit(M, df[list(alt.nodes)])
    q = (np.arange(GRID) + .5) / GRID
    for i, j in enumerate(F):
        if j in ata:
            sira = iter(np.repeat(np.quantile(df[j], q), MC))               # DoWhy do işlemini satır satır uygular
            Y = gcm.interventional_samples(M, {j: lambda _, it=sira: next(it)}, num_samples_to_draw=GRID*MC)["Y"]
            Y = Y.to_numpy().reshape(GRID, MC).mean(1)
            sonuc[i] = np.abs(Y - Y.mean()).mean()
    if onbellek is not None: onbellek[anahtar] = sonuc
    return sonuc

def shap_onem(df, test, F, tohum):
    X = df[F].to_numpy()
    model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=.08, subsample=.8,
                                      random_state=tohum).fit(X, df["Y"].to_numpy())
    arka = X[np.random.default_rng(tohum).choice(len(X), 100, replace=False)]
    d = shap.TreeExplainer(model, data=arka, feature_perturbation="interventional")
    return np.abs(np.asarray(d.shap_values(test[F].to_numpy()[:200], check_additivity=False))).mean(0)

def tv(bulunan, gercek):
    a, t = np.abs(np.asarray(bulunan, float)), np.asarray(gercek, float)
    if a.sum() < 1e-12: return 1.0                  # hiç etki bulunamadıysa tamamen yanlış
    return float(.5 * np.abs(a/a.sum() - t/t.sum()).sum())



def tek_hatali_graflar(g):
    "(hata türü, değişen ok, bozuk graf) listesi"
    dugum = sorted(g.nodes); liste = []
    def dene(tur, ok, h):
        if nx.is_directed_acyclic_graph(h): liste.append((tur, ok, h))
    for a, b in sorted(g.edges):
        h = g.copy(); h.remove_edge(a, b); dene("Silme", (a, b), h)
        h = h.copy(); h.add_edge(b, a);    dene("Ters çevirme", (a, b), h)
    for a in dugum:
        for b in dugum:
            if a != b and not g.has_edge(a, b) and not g.has_edge(b, a):
                h = g.copy(); h.add_edge(a, b); dene("Ekleme", (a, b), h)
    return liste



def tek_is(motif, no, tekrar):
    warnings.filterwarnings("ignore"); logging.disable(logging.WARNING); gcm.config.disable_progress_bars()
    s = SCM(motif, no, no % 2 == 1); tohum = 1000*no + tekrar          # çift no: doğrusal, tek no: doğrusal değil
    gcm.util.general.set_random_seed(tekrar)
    df = s.veri(N_VERI, tohum); F = s.F; gercek = np.array([s.etki[j] for j in F])
    g = s.dogru_graf(); onb = {}; ref = gcm_etki(g, df, F, onb)
    ortak = dict(motif=motif, model=no, tekrar=tekrar, tv_dogru=tv(ref, gercek),
                 tv_shap=tv(shap_onem(df, s.veri(1000, tohum + 500), F, tekrar), gercek))
    satirlar = []
    def ekle(tur, ok, a):
        satirlar.append({**ortak, "hata": tur, "ok": f"{ok[0]}->{ok[1]}" if ok else "", "Y_oku": bool(ok) and "Y" in ok,
                         "tv": tv(a, gercek), "sapma": float(np.abs(a - ref).sum() / ref.sum())})
    ekle("Hata yok (tekrar)", None, gcm_etki(g, df, F))
    for tur, ok, h in tek_hatali_graflar(g):
        ekle(tur, ok, gcm_etki(h, df, F, onb))
    return satirlar


if __name__ == "__main__":
    CIKTI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "res", "edge_errors.csv"); os.makedirs(os.path.dirname(CIKTI), exist_ok=True)
    isler = [(m, i, k) for k in range(TEKRAR) for m in MOTIFLER for i in range(N_MODEL)]
    t0 = time.time()
    parca = Parallel(n_jobs=int(os.environ.get("JOBS", 2)), verbose=1)(delayed(tek_is)(*x) for x in isler)
    S = pd.DataFrame([r for p in parca for r in p])
    S["ek_hata"] = S["tv"] - S["tv_dogru"]              # yanlış okun eklediği hata
    S["shaptan_iyi"] = S["tv"] < S["tv_shap"]
    S.to_csv(CIKTI, index=False)
    print(f"Bitti: {(time.time()-t0)/60:.1f} dakika, {len(S)} satır")
    print(S.groupby("hata").size().to_dict())
    if N_MODEL == 50: assert (S.ok != "").sum() == 25671
