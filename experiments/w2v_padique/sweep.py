import sys, numpy as np
sys.path.insert(0, "/mnt/project-files/results/w2v_padique")
import toy
# ES : budget plus grand, seed 0 et 1
for b in [60000, 300000]:
    toy.BUDGET_ES = b
    for sd in [0, 1]:
        rng = np.random.default_rng(sd)
        ctr, wtr = toy.make_pairs(rng, 3000); cva, wva = toy.make_pairs(rng, 800)
        U = rng.integers(0, toy.M, (toy.V, toy.D)); Vq = rng.integers(0, toy.M, (toy.V, toy.D))
        cur = toy.nll(toy.padic_logits(U, Vq), ctr, wtr)
        for _ in range(b):
            A = U if rng.random() < 0.5 else Vq
            i, j = rng.integers(0, toy.V), rng.integers(0, toy.D)
            old = A[i, j]
            if rng.random() < 0.2: A[i, j] = rng.integers(0, toy.M)
            else: A[i, j] = (old + int(rng.choice([-2, -1, 1, 2])) * toy.p**rng.integers(0, toy.N)) % toy.M
            new = toy.nll(toy.padic_logits(U, Vq), ctr, wtr)
            if new <= cur: cur = new
            else: A[i, j] = old
        lg = toy.padic_logits(U, Vq)
        print("ES budget", b, "seed", sd, "train", round(cur,3), "val", round(toy.nll(lg, cva, wva),3))
# STE : balayage du pas
for lr in [10.0, 100.0, 1000.0]:
    for sd in [0, 1]:
        rng = np.random.default_rng(sd)
        ctr, wtr = toy.make_pairs(rng, 3000); cva, wva = toy.make_pairs(rng, 800)
        X = rng.uniform(0, toy.M, (toy.V, toy.D)); Y = rng.uniform(0, toy.M, (toy.V, toy.D))
        opt = toy.Adam([X.shape, Y.shape], lr)
        for _ in range(toy.STEPS):
            Ui = np.round(X).astype(np.int64) % toy.M; Vi = np.round(Y).astype(np.int64) % toy.M
            vt = toy.valn((Vi @ Ui.T) % toy.M)
            g = toy.dlogits(-toy.LNP * vt, ctr, wtr)
            s = Y @ X.T
            Gs = g * np.sign(s) / (np.abs(s) + 1.0)
            opt.step([X, Y], [Gs.T @ Y, Gs @ X])
        Ui = np.round(X).astype(np.int64) % toy.M; Vi = np.round(Y).astype(np.int64) % toy.M
        lg = toy.padic_logits(Ui, Vi)
        print("STE lr", lr, "seed", sd, "train", round(toy.nll(lg, ctr, wtr),3), "val", round(toy.nll(lg, cva, wva),3))
