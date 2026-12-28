"""Comparaison de paramétrages word2vec p-adiques sur un jeu jouet.

Modèle : score s[c,w] = <v_c, u_w> dans Z/p^N (troncature de Z_p), 
P(w|c) ∝ p^(-min(v_p(s), N)), perte = NLL de la cible sur le vocabulaire.
Numpy seul (pas de torch) ; gradients écrits à la main.
"""
import json, sys, time
import numpy as np

p, N = 3, 10
M = p**N
V, D = 30, 4              # vocabulaire 30 mots, 5 groupes de 6, dimension 4
K = 6                     # taille d'un groupe
LNP = np.log(p)
STEPS = 1500
BUDGET_ES = 60000
SEEDS = [0, 1, 2]


def make_pairs(rng, n):
    c = rng.integers(0, V, n)
    same = rng.random(n) < 0.85
    w = np.where(same, (c // K) * K + rng.integers(0, K, n), rng.integers(0, V, n))
    return c, w


def valn(S):
    """v_p(S) dans Z/p^N, plafonnée à N (S = 0 donne N)."""
    v = np.zeros(S.shape, dtype=np.int64)
    for k in range(1, N + 1):
        v += (S % p**k == 0)
    return v


def padic_logits(U, Vq):
    S = (Vq @ U.T) % M
    return -LNP * valn(S)


def nll(lg, cs, ws):
    m = lg.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(lg - m).sum(1))
    return float(np.mean(lse[cs] - lg[cs, ws]))


def probs(lg):
    e = np.exp(lg - lg.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def dlogits(lg, cs, ws):
    """dNLL moyenne / d logits[c,w]."""
    Cnt = np.zeros((V, V))
    np.add.at(Cnt, (cs, ws), 1)
    n_c = Cnt.sum(1, keepdims=True)
    return (n_c * probs(lg) - Cnt) / len(cs)


def target_prob(lg, cs, ws):
    return float(probs(lg)[cs, ws].mean())


class Adam:
    def __init__(self, shapes, lr):
        self.m = [np.zeros(s) for s in shapes]
        self.v = [np.zeros(s) for s in shapes]
        self.t = 0
        self.lr = lr

    def step(self, params, grads):
        self.t += 1
        for i, (x, g) in enumerate(zip(params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9**self.t)
            vh = self.v[i] / (1 - 0.999**self.t)
            x -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def units(rng, shape):
    e = rng.integers(1, M, size=shape)
    e = np.where(e % p == 0, e + 1, e)     # unités de Z_p
    return e % M


def run_seed(seed):
    rng = np.random.default_rng(seed)
    ctr, wtr = make_pairs(rng, 3000)
    cva, wva = make_pairs(rng, 800)
    out = {}
    uniform = np.log(V)

    # --- 0. référence réelle (softmax, pas p-adique) ---
    U = rng.normal(0, 0.1, (V, D)); Vq = rng.normal(0, 0.1, (V, D))
    opt = Adam([U.shape, Vq.shape], 0.05)
    for _ in range(STEPS):
        lg = Vq @ U.T
        G = dlogits(lg, ctr, wtr)
        opt.step([U, Vq], [G.T @ Vq, G @ U])
    lg = Vq @ U.T
    out["0 réel (référence)"] = dict(train=nll(lg, ctr, wtr), val=nll(lg, cva, wva),
                                     ptgt=target_prob(lg, cva, wva), params=2*V*D, grad="oui")

    # --- 1. gradient direct sur entiers p-adiques : sensibilité ---
    U = rng.integers(0, M, (V, D)); Vq = rng.integers(0, M, (V, D))
    base = nll(padic_logits(U, Vq), ctr, wtr)
    moved, total, dl = 0, 0, []
    for _ in range(2000):
        k = rng.integers(0, N)
        delta = int(rng.choice([-1, 1])) * p**k
        A = U if rng.random() < 0.5 else Vq
        i, j = rng.integers(0, V), rng.integers(0, D)
        old = A[i, j]; A[i, j] = (old + delta) % M
        new = nll(padic_logits(U, Vq), ctr, wtr)
        A[i, j] = old
        total += 1; moved += abs(new - base) > 1e-12; dl.append(abs(new - base))
    out["1 gradient direct p-adique"] = dict(train=base, val=float("nan"), ptgt=float("nan"),
                                             params=2*V*D, grad="non (valuation localement constante)",
                                             frac_pas_qui_changent=moved/total,
                                             var_ref=float(np.median(dl)))

    # --- 2. recherche sans gradient (1+1)-ES sur entiers p-adiques ---
    U = rng.integers(0, M, (V, D)); Vq = rng.integers(0, M, (V, D))
    cur = nll(padic_logits(U, Vq), ctr, wtr)
    for _ in range(BUDGET_ES):
        A = U if rng.random() < 0.5 else Vq
        i, j = rng.integers(0, V), rng.integers(0, D)
        old = A[i, j]
        if rng.random() < 0.2:
            A[i, j] = rng.integers(0, M)
        else:
            A[i, j] = (old + int(rng.choice([-2, -1, 1, 2])) * p**rng.integers(0, N)) % M
        new = nll(padic_logits(U, Vq), ctr, wtr)
        if new <= cur:
            cur = new
        else:
            A[i, j] = old
    lg = padic_logits(U, Vq)
    out["2 sans gradient (ES)"] = dict(train=nll(lg, ctr, wtr), val=nll(lg, cva, wva),
                                       ptgt=target_prob(lg, cva, wva), params=2*V*D, grad="non")

    # --- 3. surrogat tropical : v(sum) ≈ min_i (alpha_wi + beta_ci), réels appris ---
    a = rng.uniform(0, N - 1, (V, D)); b = rng.uniform(0, N - 1, (V, D))
    opt = Adam([a.shape, b.shape], 0.05)
    for _ in range(STEPS):
        T = a[None, :, :] + b[:, None, :]          # [c, w, i]
        nu = T.min(2); am = T.argmin(2)
        dnu = -LNP * dlogits(-LNP * nu, ctr, wtr)  # d/dnu = -lnp * d/dlogit
        O = (am[:, :, None] == np.arange(D)[None, None, :]).astype(float)
        gb = np.einsum('cw,cwi->ci', dnu, O)
        ga = np.einsum('cw,cwi->wi', dnu, O)
        opt.step([a, b], [ga, gb])
    T = a[None, :, :] + b[:, None, :]
    nu_r = T.min(2)
    kU = np.clip(np.round(a), 0, N - 1).astype(np.int64)
    kV = np.clip(np.round(b), 0, N - 1).astype(np.int64)
    eU, eV = units(rng, (V, D)), units(rng, (V, D))
    U = (np.power(p, kU) * eU) % M; Vq = (np.power(p, kV) * eV) % M
    lg_true = padic_logits(U, Vq)
    nu_round = np.min(kU[None, :, :] + kV[:, None, :], axis=2)
    lg_sur = -LNP * nu_round
    out["3 surrogat tropical (réel)"] = dict(
        train=nll(lg_true, ctr, wtr), val=nll(lg_true, cva, wva), ptgt=target_prob(lg_true, cva, wva),
        params=2*V*D, grad="oui (sous-gradient)",
        nll_surrogat_val=nll(lg_sur, cva, wva),
        accord_valuation=float(np.mean(valn((Vq @ U.T) % M) == nu_round)))

    # --- 4. straight-through sur la valuation (réels ombres, arrondi) ---
    X = rng.uniform(0, M, (V, D)); Y = rng.uniform(0, M, (V, D))
    opt = Adam([X.shape, Y.shape], 100.0)
    for _ in range(STEPS):
        Ui = np.round(X).astype(np.int64) % M; Vi = np.round(Y).astype(np.int64) % M
        vt = valn((Vi @ Ui.T) % M)
        g = dlogits(-LNP * vt, ctr, wtr)
        s = Y @ X.T
        Gs = g * np.sign(s) / (np.abs(s) + 1.0)
        opt.step([X, Y], [Gs.T @ Y, Gs @ X])
    Ui = np.round(X).astype(np.int64) % M; Vi = np.round(Y).astype(np.int64) % M
    lg = padic_logits(Ui, Vi)
    out["4 straight-through (ombres réelles)"] = dict(train=nll(lg, ctr, wtr), val=nll(lg, cva, wva),
                                                      ptgt=target_prob(lg, cva, wva), params=2*V*D,
                                                      grad="oui (STE)")
    out["_uniform"] = uniform
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    for sd in SEEDS:
        r = run_seed(sd)
        for k, v in r.items():
            if k.startswith("_"):
                continue
            res.setdefault(k, []).append(v)
        print("seed", sd, "done", round(time.time() - t0, 1), "s", file=sys.stderr)
    summary = {}
    for k, runs in res.items():
        row = {"grad": runs[0]["grad"], "params": runs[0]["params"]}
        for key in ["train", "val", "ptgt"]:
            vals = np.array([r[key] for r in runs], dtype=float)
            row[key] = [float(np.nanmean(vals)), float(np.nanstd(vals))]
        for extra in runs[0]:
            if extra not in ("train", "val", "ptgt", "params", "grad"):
                row[extra] = [float(np.mean([r[extra] for r in runs]))]
        summary[k] = row
    summary["_uniform_nll"] = float(np.log(V))
    with open(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/results/w2v_padique/resultats.json", "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    for k, row in summary.items():
        if k.startswith("_"):
            continue
        print(f"{k:40s} train={row['train'][0]:.3f} val={row['val'][0]:.3f}±{row['val'][1]:.3f} "
              f"ptgt={row['ptgt'][0]:.3f} extra={ {e: round(row[e][0],3) for e in row if e not in ('grad','params','train','val','ptgt')} }")
    print("uniforme", np.log(V), "temps", round(time.time() - t0, 1))
