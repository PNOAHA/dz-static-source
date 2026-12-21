"""phase_mixdrift.py — H 线 Battery 1 论文 identifiability 核心图:mixing 时变幅度 × drift 幅度相图。

诊断(drift_bias_mp)已定案:drift 幅度可识别性由 mixing 时变性单一决定——mt=0(常数权重)→恢复率 1.04
(完美),mt=0.15→0.57;与源可分性 ρ 及算法(正则/步数)无关。本脚本在 (mt × δ) 平面标定:
  ① drift 恢复率 ratio = δ̂/(-δ_true) —— 期望 mt=0 行≈1.0,沿 mt 增大衰减到~0.5(核心结果)
  ② 静态假设代价 werr_gain = (werr_d0-werr_full)/werr_d0 —— 期望随 δ 单调升(第二结果)
固定 ρ(t_ov=0.30,已证无关,降为 robustness)。**去掉 held-out**(诊断证其对 drift 补偿钝)——
所有指标用 train 权重 + ground truth,每格只 FULL+DRIFT0 各 restart(比 canary 省 2 heldout/格)。

4 卡 mp.spawn round-robin,per-cell npz 幂等续跑。跑法:
  cd /private/battery1 && nohup python -u phase_mixdrift.py --preset canary --world 4 --out out_mixdrift > mix.log 2>&1 &
GO 判据:相图应显示 mt=0 列高恢复率、随 mt 单调衰减 = 可识别性由 mixing 时变性决定(论文核心图)。
依赖同目录 phase_canary.py + tvw_common.py。
"""
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "gpu_smoke"))

import numpy as np
import torch

import phase_canary as pc
from tvw_common import cost_matrix, eps_schedule, make_grid

T_OV_FIXED = 0.30          # 固定源重叠(已证 drift 恢复与 ρ 无关)
MT_MAX = 0.30              # mixing 时变幅度上限(0=常数权重 → drift 完美可识别)
DR_MAX = 400.0            # drift 幅度上限(Ma)

PRESETS = {
    "canary": dict(n_mt=7, n_dr=7, na=64, nh=16, B_train=40, B_test=12,
                   n_grains=300, steps=500, restarts=2),   # 49 格,4 卡 ~1.5 h
    "fine": dict(n_mt=7, n_dr=7, na=64, nh=16, B_train=40, B_test=12,
                 n_grains=300, steps=500, restarts=3),      # 更稳,~2 h
    "quick": dict(n_mt=5, n_dr=5, na=48, nh=12, B_train=32, B_test=8,
                  n_grains=300, steps=400, restarts=2),     # 25 格,~40 min
    "tiny": dict(n_mt=3, n_dr=3, na=32, nh=8, B_train=14, B_test=4,
                 n_grains=220, steps=180, restarts=1),      # 本地 CPU 验证
}
LAM_DRIFT = 5e-4


def gen(t_ov, drift_ma, grid, cfg, seed, mt):
    """同 phase_canary.gen_cell,mixing 趋势幅度 mt 可调(0=常数权重)。"""
    rng = np.random.default_rng(seed)
    A_center = pc.A_FAR + (pc.A_NEAR - pc.A_FAR) * t_ov
    driftA = np.array([-drift_ma, 0.0])
    B = cfg["B_train"] + cfg["B_test"]
    s_t = rng.uniform(0, 1, B)
    w_A = np.clip(0.45 + mt * s_t + rng.normal(0, 0.02, B), 0.05, 0.95)
    beta = np.zeros((B, grid["G"]))
    for i in range(B):
        nA = rng.binomial(cfg["n_grains"], w_A[i])
        a1, h1 = pc._sample(rng, A_center, driftA, s_t[i], nA)
        a2, h2 = pc._sample(rng, pc.B_CENTER, np.zeros(2), s_t[i], cfg["n_grains"] - nA)
        beta[i] = pc._hist(np.concatenate([a1, a2]), np.concatenate([h1, h2]), grid)
    D = np.zeros((2, grid["G"]))
    for k, c in enumerate([A_center, pc.B_CENTER]):
        a, h = pc._sample(rng, c, np.zeros(2), 0.0, 20000)
        D[k] = pc._hist(a, h, grid)
    t = torch.float32
    return {"beta": torch.tensor(beta[:cfg["B_train"]], dtype=t),
            "s_t": torch.tensor(s_t[:cfg["B_train"]], dtype=t),
            "D_base": torch.tensor(D, dtype=t),
            "w_true": torch.tensor(w_A[:cfg["B_train"]], dtype=t)}


def eval_cell(mt, drift_ma, grid, C, sched, cfg, device, seed):
    pc.LAM_DRIFT = LAM_DRIFT
    data = gen(T_OV_FIXED, drift_ma, grid, cfg, seed, mt)
    D = data["D_base"].to(device)
    bf = min((pc._fit(data, grid, C, sched, True, seed + 100 * r, cfg, device)
              for r in range(cfg["restarts"])), key=lambda f: f["S"])
    bd = min((pc._fit(data, grid, C, sched, False, seed + 50 + 100 * r, cfg, device)
              for r in range(cfg["restarts"])), key=lambda f: f["S"])
    w_true = data["w_true"].numpy()
    wf, a = pc._arc_weight(bf, D, device)
    wd, _ = pc._arc_weight(bd, D, device)
    werr_full = float(np.mean(np.abs(wf - w_true)))
    werr_d0 = float(np.mean(np.abs(wd - w_true)))
    werr_gain = (werr_d0 - werr_full) / max(werr_d0, 1e-6)
    de = float(bf["model"].delta_phys().detach().cpu()[a, 0].item())
    ratio = de / (-drift_ma) if drift_ma > 1e-6 else np.nan   # δ=0 列无定义
    drift_rel = abs(de - (-drift_ma)) / max(drift_ma, 40.0)
    return {"mt": mt, "drift": drift_ma, "delta_est": de, "ratio": ratio,
            "drift_rel": drift_rel, "werr_full": werr_full, "werr_d0": werr_d0,
            "werr_gain": werr_gain}


def worker(rank, world, cells, args, cfg):
    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    if use_cuda:
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = f"cuda:{rank % torch.cuda.device_count()}"
    else:
        device = "cpu"
    grid = make_grid(cfg["na"], cfg["nh"], device)
    C = cost_matrix(grid)
    sched = eps_schedule(blur=pc.BLUR, factor=0.75, n_last=30)
    for idx in range(rank, len(cells), world):
        i, j, mt, dr = cells[idx]
        fp = os.path.join(args.out, f"cell_{i:02d}_{j:02d}.npz")
        if os.path.exists(fp):
            continue
        r = eval_cell(mt, dr, grid, C, sched, cfg, device, seed=2000 + i * 100 + j)
        np.savez(fp, i=i, j=j, **r)
        rs = "nan" if np.isnan(r["ratio"]) else f"{r['ratio']:.3f}"
        print(f"[w{rank}] cell({i},{j}) mt={mt:.2f} δ={dr:.0f} → δ̂={r['delta_est']:+7.1f} "
              f"ratio={rs} wgain={r['werr_gain']:+.2f}", flush=True)


def build_figure(M, mt_ax, dr_ax, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ni, nj = M["ratio"].shape
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    def _hm(ax, Z, title, cmap, vmin, vmax):
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(nj)); ax.set_xticklabels([f"{d:.0f}" for d in dr_ax])
        ax.set_yticks(np.arange(ni)); ax.set_yticklabels([f"{m:.2f}" for m in mt_ax])
        ax.set_xlabel("source drift delta_age (Ma)")
        ax.set_ylabel("mixing time-variation amplitude  mt")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)

    _hm(axes[0], M["ratio"], "drift recovery ratio  d_est / d_true  (1=perfect, .5=half)",
        "RdBu", 0.3, 1.1)
    _hm(axes[1], M["werr_gain"], "static-assumption cost  (werr_d0-werr_full)/werr_d0",
        "viridis", 0.0, 0.4)
    _hm(axes[2], M["drift_rel"], "drift recovery rel.err (low=accurate)", "viridis_r", 0, 1)
    fig.suptitle("H-line Battery 1 - mixing x drift identifiability phase diagram "
                 "(rho fixed; higher mt => drift unidentifiable)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_mixdrift.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="canary", choices=list(PRESETS))
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_mixdrift")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = PRESETS[args.preset]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    mt_ax = np.linspace(0.0, MT_MAX, cfg["n_mt"])
    dr_ax = np.linspace(0.0, DR_MAX, cfg["n_dr"])
    cells = [(i, j, float(mt_ax[i]), float(dr_ax[j]))
             for i in range(cfg["n_mt"]) for j in range(cfg["n_dr"])]
    print(f"[mixdrift] preset={args.preset} world={args.world} cells={len(cells)} "
          f"restarts={cfg['restarts']} grid={cfg['na']}x{cfg['nh']} t_ov={T_OV_FIXED} "
          f"cuda={torch.cuda.is_available()}", flush=True)

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    if args.world > 1 and use_cuda:
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, cells, args, cfg), nprocs=args.world, join=True)
    else:
        worker(0, 1, cells, args, cfg)

    ni, nj = cfg["n_mt"], cfg["n_dr"]
    keys = ["ratio", "drift_rel", "delta_est", "werr_full", "werr_d0", "werr_gain"]
    M = {k: np.full((ni, nj), np.nan) for k in keys}
    got = 0
    for i in range(ni):
        for j in range(nj):
            fp = os.path.join(args.out, f"cell_{i:02d}_{j:02d}.npz")
            if os.path.exists(fp):
                d = np.load(fp)
                for k in keys:
                    M[k][i, j] = float(d[k])
                got += 1
    build_figure(M, mt_ax, dr_ax, args.out)

    # 汇总:每 mt 行的平均恢复率(仅 δ>0 列),每 δ 列的平均代价
    ratio_by_mt = np.nanmean(M["ratio"], axis=1)
    cost_by_dr = np.nanmean(M["werr_gain"], axis=0)
    lines = [f"H 线 mixing×drift 相图报告  preset={args.preset} cells={got}/{len(cells)} "
             f"wall={time.time()-t0:.0f}s  grid={cfg['na']}x{cfg['nh']} restarts={cfg['restarts']}",
             "",
             "=== ① drift 恢复率 随 mixing 时变幅度 mt (每行平均, δ>0) ===",]
    for i in range(ni):
        lines.append(f"  mt={mt_ax[i]:.2f}: mean ratio = {ratio_by_mt[i]:.3f}")
    lines += ["", "=== ② 静态假设代价 werr_gain 随 drift δ (每列平均) ==="]
    for j in range(nj):
        lines.append(f"  δ={dr_ax[j]:.0f} Ma: mean werr_gain = {cost_by_dr[j]:+.3f}")
    r_lo, r_hi = ratio_by_mt[0], ratio_by_mt[-1]
    lines += ["",
              f"头条: mt=0 恢复率 {r_lo:.2f} → mt={MT_MAX:.2f} 恢复率 {r_hi:.2f}",
              f"代价单调性: δ=0 gain {cost_by_dr[0]:+.2f} → δ={DR_MAX:.0f} gain {cost_by_dr[-1]:+.2f}"]
    ident_ok = (r_lo > 0.85) and (r_lo - r_hi > 0.2)
    cost_ok = cost_by_dr[-1] - cost_by_dr[0] > 0.1
    lines.append(f"VERDICT: {'CONFIRMED' if ident_ok and cost_ok else 'REVIEW'} — "
                 + ("mt=0 高恢复率且随 mt 单调衰减(可识别性由 mixing 时变性决定)"
                    " + 代价随 δ 单调,两结果成立" if ident_ok and cost_ok else
                    "见汇总,可识别性/代价趋势不如预期,查设定"))
    report = "\n".join(lines)
    print("\n" + report, flush=True)
    with open(os.path.join(args.out, "mixdrift_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    np.savez(os.path.join(args.out, "mixdrift_result.npz"),
             mt_ax=mt_ax, dr_ax=dr_ax, **{k: M[k] for k in keys})
    print(f"\n[done] {args.out}/ wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
