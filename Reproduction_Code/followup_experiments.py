"""Follow-up experiments for notebook 01 (the three 'cheap next experiments').
Run:  python followup_experiments.py        (one process per job, 1 thread each)
Results -> results_replication/followup/<tag>.json  (existing results are never touched).
"""
import json, os, sys, time
from multiprocessing import Pool
import torch
import pc_core as pc

OUT = "results_replication/followup"
SIZES_HID = [600, 600]
SEEDS = [0, 1, 2]
T_MEASURE = [20, 50, 200]          # inference budgets at which alignment is measured on trained weights
CKPT_EPOCHS = {1, 4, 10, 20, 30}   # epochs at which to measure alignment on the current weights


def align_at(net, data, sigma0, beta, n_probe):
    a0, tg = data.x_train[:n_probe], data.t_train[:n_probe]
    gWb, gbb = pc.bp_grads(net, a0, tg)
    out = {}
    for T in T_MEASURE:
        gWp, gbp, _ = pc.pc_grads(net, a0, tg, pc.PCConfig(T=T, beta=beta, sigma0=sigma0))
        out[str(T)] = dict(global_=pc.global_alignment(gWp, gbp, gWb, gbb),
                           layers=pc.layer_alignment(gWp, gWb),
                           ratio=[(p.norm() / b.norm()).item() for p, b in zip(gWp, gWb)])
    return out


def job(spec):
    tag, method, sigma0, T, beta, epochs, seed = spec
    path = f"{OUT}/{tag}.json"
    if os.path.exists(path):
        return tag, "cached"
    torch.set_num_threads(1)
    data = pc.load_data("mnist", n_val=10_000, clip=0.01, device="cpu")
    sizes = [data.x_train.shape[1]] + SIZES_HID + [10]
    ckpt = {}
    cb = None
    if method == "pc":
        def cb(net, ep, it):
            if ep in CKPT_EPOCHS and ep <= epochs:
                ckpt[str(ep)] = dict(iter=it, align=align_at(net, data, sigma0, beta, 200))
    pcfg = None if method == "bp" else pc.PCConfig(T=T, beta=beta, sigma0=sigma0)
    t0 = time.time()
    net, log = pc.train(method, data, sizes, seed=seed, epochs=epochs, batch=20, lr=1e-3, pc_cfg=pcfg,
                        eval_every=250, align_every=500 if method == "pc" else 0, device="cpu",
                        verbose=False, epoch_callback=cb)
    log["seconds"] = time.time() - t0
    log["spec"] = dict(tag=tag, method=method, sigma0=sigma0, T=T, beta=beta, epochs=epochs, seed=seed)
    if method == "pc":
        log["ckpt_align"] = ckpt
        log["final_align_1000"] = align_at(net, data, sigma0, beta, 1000)   # bigger probe batch
    json.dump(log, open(path, "w"))
    return tag, f"{log['seconds']:.0f}s  val {log['final_val_err']:.2f}%  train {log['train_err'][-1]:.2f}%"


def specs():
    S = []
    for sd in SEEDS:
        # Exp 1: longer training (30 epochs), same settings as the main run
        S.append((f"E1_bp_seed{sd}", "bp", None, None, None, 30, sd))
        for s0 in (1, 100):
            S.append((f"E1_pc_S{s0}_seed{sd}", "pc", s0, 20, 0.1, 30, sd))
        # Exp 2: T = 50 for Sigma0 = 100 (10 epochs, comparable with the main run)
        S.append((f"E2_pc_S100_T50_seed{sd}", "pc", 100, 50, 0.1, 10, sd))
        # Exp 3: beta sensitivity for Sigma0 = 1 (10 epochs)
        for b in (0.05, 0.2):
            S.append((f"E3_pc_S1_beta{b}_seed{sd}", "pc", 1, 20, b, 10, sd))
    return S


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    S = sorted(specs(), key=lambda s: -(s[5] * (s[3] or 1)))      # longest first
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as p:
        for tag, msg in p.imap_unordered(job, S):
            print(tag, msg, flush=True)
