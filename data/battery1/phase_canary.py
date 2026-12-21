"""phase_canary.py — H 线 Battery 1 第一波:可识别性相图金丝雀(4 卡并行)。

科学问题:在(源重叠 ρ × 漂移幅度 δ)平面上,source-drift 与 mixing-change 何处可被数据分开、
何处本质简并?每格点用已知 ground-truth 合成数据,FULL(可漂移)vs DRIFT0(静态字典)各多 restart,
测 drift 恢复精度 + held-out 分离度 → 画可识别/简并边界 = 论文第一张核心图 + 强化版 go/no-go。

4 卡并行:torch.multiprocessing spawn,每卡一 worker 绑定 rank,round-robin 分格点,per-cell
原子写 npz + skip-if-exists 幂等续跑(复用第三篇 job-array 纪律)。单训练显存 <1GB → 单卡串行富余。

跑法(容器 4 卡):  nohup python -u phase_canary.py --preset canary --world 4 --out out_canary &
本地 CPU 验证:      python phase_canary.py --preset tiny --world 1 --out out_tiny
GO 判据:相图同时存在可识别格点(边界一侧)与简并格点(另一侧)=有结构 → 值得上全量 Battery 1。

依赖 tvw_common.py(同目录 or ../gpu_smoke)。容器部署把 tvw_common.py 拷到本目录即可自包含。
"""
import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                   # 容器:tvw_common 拷到同目录
sys.path.insert(0, os.path.join(_HERE, "..", "gpu_smoke"))  # 本地开发:从 gpu_smoke 借

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from tvw_common import (AGE_MAX, AGE_MIN, HALF_RANGE, HF_MAX, HF_MIN, TVWDict,
                        cost_matrix, data_self_potentials, eps_schedule,
                        make_grid, match_atoms, sinkhorn_divergence,
                        smoothness_penalty, warp_atoms)

# ---- 相图判据阈值(与 RESUME Battery1 §一致) ----
TH = {
    "drift_rel": 0.35,     # drift 恢复相对误差 ≤ 此 → drift 恢复"准"(有 ground truth)
    "werr_gain": 0.10,     # (werr_d0-werr_full)/werr_d0 ≥ 此 → drift 自由度换来权重恢复改善 → 可识别
    "sep_frac": 0.05,      # held-out 分离度(仅记录,不进判据——Battery0 default 证其对 drift 补偿钝)
}
LAM_SMOOTH = 1e-5
LAM_DRIFT = 5e-4
BLUR = 0.02
EVAL_TOL, EVAL_EXTRA = 5e-3, 300

# 两端元:A=可漂移(t_ov 沿此线从"远/易分"滑向"近/难分"),B=静态克拉通(固定)
A_FAR = np.array([300.0, 6.0])     # (age Ma, εHf) 低重叠端
A_NEAR = np.array([1650.0, -5.0])  # 高重叠端(逼近 B)
B_CENTER = np.array([1850.0, -8.0])
SIG_AGE, SIG_HF = 60.0, 3.0
DRIFT_MAX_MA = 400.0

PRESETS = {
    "canary": dict(n_ov=7, n_drift=7, na=64, nh=16, B_train=40, B_test=12,
                   n_grains=300, steps=500, restarts=3, ho_steps=180),
    "quick": dict(n_ov=5, n_drift=5, na=48, nh=12, B_train=32, B_test=8,
                  n_grains=300, steps=400, restarts=2, ho_steps=150),
    "tiny": dict(n_ov=3, n_drift=3, na=32, nh=8, B_train=14, B_test=4,
                 n_grains=220, steps=180, restarts=1, ho_steps=80),
}


def _sample(rng, center, drift_vec, s, n):
    age = rng.normal(center[0] + drift_vec[0] * s, SIG_AGE, n)
    hf = rng.normal(center[1] + drift_vec[1] * s, SIG_HF, n)
    age = np.clip(age, AGE_MIN + 1e-3, AGE_MAX - 1e-3)
    hf = np.clip(hf, HF_MIN + 1e-3, HF_MAX - 1e-3)
    return age, hf


def _hist(age, hf, grid):
    H, _, _ = np.histogram2d(hf, age, bins=[grid["hf_edges"], grid["age_edges"]])
    H = gaussian_filter(H, sigma=1.0, mode="constant").ravel() + 1e-12
    return H / H.sum()


def _age_w1(pa, pb, grid):
    """两 base 分布的 age-marginal 1-Wasserstein(归一化 age),作重叠标注 ρ(小=重叠高)。"""
    na, nh = grid["na"], grid["nh"]
    ma = pa.reshape(nh, na).sum(0)
    mb = pb.reshape(nh, na).sum(0)
    x = (grid["age_c"] - AGE_MIN) / (AGE_MAX - AGE_MIN)
    dx = np.diff(x, prepend=x[0])
    return float(np.sum(np.abs(np.cumsum(ma) - np.cumsum(mb)) * dx))


def gen_cell(t_ov, drift_ma, grid, cfg, seed):
    """参数化合成:t_ov∈[0,1] 控源重叠(A 从远滑向 B),drift_ma=A 沿 age 的记录跨度总漂移。"""
    rng = np.random.default_rng(seed)
    A_center = A_FAR + (A_NEAR - A_FAR) * t_ov
    driftA = np.array([-drift_ma, 0.0])
    B = cfg["B_train"] + cfg["B_test"]
    s_t = rng.uniform(0, 1, B)
    w_A = np.clip(0.45 + 0.15 * s_t + rng.normal(0, 0.02, B), 0.05, 0.95)  # 弱 mixing 趋势
    beta = np.zeros((B, grid["G"]))
    for i in range(B):
        nA = rng.binomial(cfg["n_grains"], w_A[i])
        a1, h1 = _sample(rng, A_center, driftA, s_t[i], nA)
        a2, h2 = _sample(rng, B_CENTER, np.zeros(2), s_t[i], cfg["n_grains"] - nA)
        beta[i] = _hist(np.concatenate([a1, a2]), np.concatenate([h1, h2]), grid)
    D = np.zeros((2, grid["G"]))          # 真 base atom(A 在 s=0, 即 atom 0)
    for k, (c, dv) in enumerate([(A_center, np.zeros(2)), (B_CENTER, np.zeros(2))]):
        a, h = _sample(rng, c, dv, 0.0, 20000)
        D[k] = _hist(a, h, grid)
    rho = _age_w1(D[0], D[1], grid)
    t = torch.float32
    return {
        "beta": torch.tensor(beta[:cfg["B_train"]], dtype=t),
        "beta_test": torch.tensor(beta[cfg["B_train"]:], dtype=t),
        "s_t": torch.tensor(s_t[:cfg["B_train"]], dtype=t),
        "s_t_test": torch.tensor(s_t[cfg["B_train"]:], dtype=t),
        "D_base": torch.tensor(D, dtype=t), "rho": rho, "drift_true": drift_ma,
        "w_true": torch.tensor(w_A[:cfg["B_train"]], dtype=t),
    }


def _fit(data, grid, C, sched, drift_free, seed, cfg, device):
    beta = data["beta"].to(device)
    s_t = data["s_t"].to(device)
    gbb = data_self_potentials(beta, C, sched)
    init = beta.mean(0).view(grid["nh"], grid["na"])
    model = TVWDict(2, grid["nh"], grid["na"], beta.shape[0], drift_free, seed,
                    init_img=init).to(device)
    groups = [{"params": [model.logits], "lr": 0.05},
              {"params": [model.Wlogits], "lr": 0.05}]
    if drift_free:
        groups.append({"params": [model.delta], "lr": 0.05})
    opt = torch.optim.Adam(groups)
    decay_at = int(0.6 * cfg["steps"])
    for step in range(cfg["steps"]):
        if step == decay_at:
            for gp in opt.param_groups:
                gp["lr"] *= 0.3
        opt.zero_grad()
        alpha, w, rho_img = model(s_t)
        surr, _, _ = sinkhorn_divergence(alpha, beta, C, sched, gbb)
        loss = surr.mean() + LAM_SMOOTH * smoothness_penalty(rho_img)
        if drift_free:
            loss = loss + LAM_DRIFT * model.delta.pow(2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        alpha, w, rho_img = model(s_t)
        _, val, _ = sinkhorn_divergence(alpha, beta, C, sched, gbb,
                                        tol=EVAL_TOL, extra_max=EVAL_EXTRA)
    return {"model": model, "S": float(val.mean()), "rho_img": rho_img,
            "rho2": rho_img.view(2, -1)}


def _heldout(fit, data, C, sched, cfg, device):
    m = fit["model"]
    beta = data["beta_test"].to(device)
    s_t = data["s_t_test"].to(device)
    gbb = data_self_potentials(beta, C, sched)
    with torch.no_grad():
        atoms_t = warp_atoms(m.atoms_img(), m.delta_phys(), s_t)
    Wlog = torch.zeros(beta.shape[0], 2, device=device, requires_grad=True)
    opt = torch.optim.Adam([Wlog], lr=0.05)
    for _ in range(cfg["ho_steps"]):
        opt.zero_grad()
        w = torch.softmax(Wlog, dim=1)
        alpha = (w.unsqueeze(2) * atoms_t).sum(1).clamp_min(1e-12)
        alpha = alpha / alpha.sum(1, keepdim=True)
        surr, _, _ = sinkhorn_divergence(alpha, beta, C, sched, gbb)
        surr.mean().backward()
        opt.step()
    with torch.no_grad():
        w = torch.softmax(Wlog, dim=1)
        alpha = (w.unsqueeze(2) * atoms_t).sum(1).clamp_min(1e-12)
        alpha = alpha / alpha.sum(1, keepdim=True)
        _, val, _ = sinkhorn_divergence(alpha, beta, C, sched, gbb,
                                        tol=EVAL_TOL, extra_max=EVAL_EXTRA)
    return float(val.mean())


def _arc_weight(fit, D, device):
    """取模型对'可漂移端元(真 atom 0)'的权重轨迹(标签对齐后)。"""
    perm = match_atoms(fit["rho2"].to(device), D)
    a = perm.index(0)
    w = torch.softmax(fit["model"].Wlogits.detach(), dim=1).cpu().numpy()[:, a]
    return w, a


def eval_cell(t_ov, drift_ma, grid, C, sched, cfg, device, base_seed):
    data = gen_cell(t_ov, drift_ma, grid, cfg, base_seed)
    D = data["D_base"].to(device)
    best_full = min((_fit(data, grid, C, sched, True, base_seed + 100 * r, cfg, device)
                     for r in range(cfg["restarts"])), key=lambda f: f["S"])
    best_d0 = min((_fit(data, grid, C, sched, False, base_seed + 50 + 100 * r, cfg, device)
                   for r in range(cfg["restarts"])), key=lambda f: f["S"])
    ho_full = _heldout(best_full, data, C, sched, cfg, device)
    ho_d0 = _heldout(best_d0, data, C, sched, cfg, device)
    w_true = data["w_true"].numpy()
    wf, a_idx = _arc_weight(best_full, D, device)
    wd, _ = _arc_weight(best_d0, D, device)
    werr_full = float(np.mean(np.abs(wf - w_true)))
    werr_d0 = float(np.mean(np.abs(wd - w_true)))
    werr_gain = (werr_d0 - werr_full) / max(werr_d0, 1e-6)   # >0 = FULL 权重更准 = drift 可识别
    delta_est = float((best_full["model"].delta_phys().detach().cpu()[a_idx, 0]).item())
    drift_rel = abs(delta_est - (-drift_ma)) / max(drift_ma, 40.0)
    sep = (ho_d0 - ho_full) / max(ho_full, 1e-9)             # 记录用(held-out,对 drift 补偿钝)
    identifiable = (drift_rel <= TH["drift_rel"]) and (werr_gain >= TH["werr_gain"])
    return {"rho": data["rho"], "drift_true": drift_ma, "delta_est": delta_est,
            "drift_rel": drift_rel, "sep": sep, "ho_full": ho_full, "ho_d0": ho_d0,
            "werr_full": werr_full, "werr_d0": werr_d0, "werr_gain": werr_gain,
            "identifiable": bool(identifiable)}


def worker(rank, world, cells, args, cfg):
    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    if use_cuda:
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = f"cuda:{rank % torch.cuda.device_count()}"
    else:
        device = "cpu"
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(world, 1)))
    grid = make_grid(cfg["na"], cfg["nh"], device)
    C = cost_matrix(grid)
    sched = eps_schedule(blur=BLUR, factor=0.75, n_last=30)
    for idx in range(rank, len(cells), world):
        i, j, t_ov, drift_ma = cells[idx]
        fp = os.path.join(args.out, f"cell_{i:02d}_{j:02d}.npz")
        if os.path.exists(fp):
            continue
        seed = 1000 + i * 100 + j
        r = eval_cell(t_ov, drift_ma, grid, C, sched, cfg, device, seed)
        np.savez(fp, i=i, j=j, t_ov=t_ov, **r)
        print(f"[w{rank}] cell({i},{j}) ρ={r['rho']:.3f} δ={drift_ma:.0f} "
              f"δ̂={r['delta_est']:+.0f} rel={r['drift_rel']:.2f} "
              f"wgain={r['werr_gain']:+.2f} {'ID' if r['identifiable'] else '--'}", flush=True)


def build_figure(M, out_dir):
    """全英文标签(容器无中文字体);y 轴按 ρ 显式排序标注(避免 extent 与非线性 ρ 错位)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rho_axis = np.nanmean(M["rho"], axis=1)       # 每 t_ov 行(i)的平均 ρ
    drift_axis = M["drift_true"][0]
    order = np.argsort(rho_axis)                   # 按 ρ 升序重排行 → y 轴下=难分/上=易分
    rho_s = rho_axis[order]
    ni, nj = M["identifiable"].shape
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    def _hm(ax, Z, title, cmap, vmin=None, vmax=None):
        im = ax.imshow(Z[order], origin="lower", aspect="auto", cmap=cmap,
                       vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(nj))
        ax.set_xticklabels([f"{d:.0f}" for d in drift_axis])
        ax.set_yticks(np.arange(ni))
        ax.set_yticklabels([f"{r:.2f}" for r in rho_s])
        ax.set_xlabel("source drift delta_age (Ma)")
        ax.set_ylabel("source separability rho (age-W1; high=separable)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)

    _hm(axes[0], M["drift_rel"], "drift recovery rel.err (low=accurate)", "viridis_r", 0, 1)
    _hm(axes[1], M["werr_gain"], "drift identifiability gain (werr_d0-werr_full)/werr_d0",
        "RdBu", -0.4, 0.4)
    _hm(axes[2], M["identifiable"].astype(float),
        "identifiable region (1 = drift & mixing separable)", "Greens", 0, 1)
    n_id = int(np.nansum(M["identifiable"]))
    n_tot = M["identifiable"].size
    fig.suptitle(f"H-line Battery 1 canary - identifiability phase diagram "
                 f"({n_id}/{n_tot} identifiable)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_phase_canary.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="canary", choices=list(PRESETS))
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_canary")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = PRESETS[args.preset]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    ov = np.linspace(0.05, 0.95, cfg["n_ov"])
    dr = np.linspace(0.0, DRIFT_MAX_MA, cfg["n_drift"])
    cells = [(i, j, float(ov[i]), float(dr[j]))
             for i in range(cfg["n_ov"]) for j in range(cfg["n_drift"])]
    print(f"[cfg] preset={args.preset} world={args.world} cells={len(cells)} "
          f"restarts={cfg['restarts']} grid={cfg['na']}x{cfg['nh']} "
          f"cuda={torch.cuda.is_available()}", flush=True)

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    if args.world > 1 and use_cuda:
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, cells, args, cfg), nprocs=args.world, join=True)
    else:
        worker(0, 1, cells, args, cfg)   # 本地 CPU / 单进程

    # ---- merge 分片 → 矩阵 ----
    ni, nj = cfg["n_ov"], cfg["n_drift"]
    keys = ["rho", "drift_true", "delta_est", "drift_rel", "sep", "ho_full",
            "ho_d0", "werr_full", "werr_d0", "werr_gain", "identifiable"]
    M = {k: np.full((ni, nj), np.nan) for k in keys}
    got = 0
    for i in range(ni):
        for j in range(nj):
            fp = os.path.join(args.out, f"cell_{i:02d}_{j:02d}.npz")
            if not os.path.exists(fp):
                continue
            d = np.load(fp)
            for k in keys:
                M[k][i, j] = float(d[k])
            got += 1
    build_figure(M, args.out)

    n_id = int(np.nansum(M["identifiable"]))
    n_tot = int(np.sum(~np.isnan(M["identifiable"])))
    has_id = n_id > 0
    has_deg = (n_tot - n_id) > 0
    go = has_id and has_deg                       # 有边界(既有可识别又有简并)=有结构
    lines = [
        f"H 线 Battery 1 canary 相图报告  preset={args.preset} world={args.world} "
        f"cells={got}/{len(cells)}  wall={time.time()-t0:.0f}s",
        f"grid={cfg['na']}x{cfg['nh']} restarts={cfg['restarts']} steps={cfg['steps']}",
        f"可识别格点 {n_id}/{n_tot} (可识别={has_id}, 简并={has_deg})",
        f"ρ 范围 [{np.nanmin(M['rho']):.3f},{np.nanmax(M['rho']):.3f}]  "
        f"δ 范围 [0,{DRIFT_MAX_MA:.0f}] Ma",
        "",
        f"VERDICT: {'GO(相图有可识别/简并边界=有结构,值得上全量 Battery 1)' if go else 'REVIEW(相图无边界:'+('全可识别→合成太易需加大重叠' if not has_deg else '全简并→查模型/正则')+')'}",
    ]
    report = "\n".join(lines)
    print("\n" + report, flush=True)
    with open(os.path.join(args.out, "phase_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    np.savez(os.path.join(args.out, "phase_result.npz"),
             go=go, preset=args.preset, **{k: M[k] for k in keys})
    print(f"\n[done] {args.out}/  wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
