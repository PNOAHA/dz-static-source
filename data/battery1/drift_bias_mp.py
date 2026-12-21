"""drift_bias_mp.py — drift_bias_diag 的 4 卡并行版(~20min 满载,替代单卡 ~2h)。

判定 canary"漂移恢复率≈0.5"是 artifact 还是物理简并。已知(canary 第一点):λ=0 steps=500 仍 0.54
→ 正则基本出局。本脚本把全部对照配置铺成任务列表,mp.spawn 4 worker round-robin 并行,
per-task npz 幂等续跑,主进程汇总 + VERDICT。

三组对照(见每个 task 的 group):
  reg   正则扫描 λ∈{0,1e-4,5e-4,2e-3}(steps=500,mt=0.15) —— λ 越大恢复率越低?(平方罚拽 δ)
  conv  收敛检验 λ∈{0,5e-4}(steps=1500,mt=0.15)        —— 1500 步后 δ̂ 是否爬向真值?
  mix   mixing 对照 λ=0(steps=1500,mt∈{0,0.15})        —— 常数权重 vs 有趋势,测简并根源

判据(以 conv 的 λ=0 steps=1500 平均恢复率为准):
  >0.85 ARTIFACT / 0.65-0.85 PARTIAL / <0.65 PHYSICAL。
  另:mix 的 mt=0 显著高于 mt=0.15 → 简并根源=mixing 趋势(可写论文)。

跑法:  cd /private/battery1 && nohup python -u drift_bias_mp.py --world 4 > diagmp.log 2>&1 &
       tail -f diagmp.log
依赖同目录 phase_canary.py + tvw_common.py。
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

import phase_canary as pc
from tvw_common import cost_matrix, eps_schedule, make_grid

CELLS = [(0.30, 400.0), (0.70, 400.0)]   # (t_ov, drift_ma);大 δ 最能暴露偏差,两档源重叠
RESTARTS = 2


def build_tasks():
    T, tid = [], 0
    for lam in [0.0, 1e-4, 5e-4, 2e-3]:                       # reg
        for (t_ov, dm) in CELLS:
            T.append(dict(id=tid, group="reg", t_ov=t_ov, drift=dm,
                          lam=lam, steps=500, mt=0.15)); tid += 1
    for lam in [0.0, 5e-4]:                                   # conv
        for (t_ov, dm) in CELLS:
            T.append(dict(id=tid, group="conv", t_ov=t_ov, drift=dm,
                          lam=lam, steps=1500, mt=0.15)); tid += 1
    for mt in [0.0, 0.15]:                                    # mix
        for (t_ov, dm) in CELLS:
            T.append(dict(id=tid, group="mix", t_ov=t_ov, drift=dm,
                          lam=0.0, steps=1500, mt=mt)); tid += 1
    return T


def gen(t_ov, drift_ma, grid, cfg, seed, mt):
    """同 phase_canary.gen_cell,但 mixing 趋势幅度 mt 可调(0=常数权重对照)。"""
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
            "beta_test": torch.tensor(beta[cfg["B_train"]:], dtype=t),
            "s_t": torch.tensor(s_t[:cfg["B_train"]], dtype=t),
            "s_t_test": torch.tensor(s_t[cfg["B_train"]:], dtype=t),
            "D_base": torch.tensor(D, dtype=t), "rho": 0.0, "drift_true": drift_ma,
            "w_true": torch.tensor(w_A[:cfg["B_train"]], dtype=t)}


def run_task(task, grid, C, sched, device, seed=777):
    pc.LAM_DRIFT = task["lam"]                                # _fit 读模块级常量
    cfg = dict(pc.PRESETS["canary"])
    cfg["steps"], cfg["restarts"] = task["steps"], RESTARTS
    data = gen(task["t_ov"], task["drift"], grid, cfg, seed, task["mt"])
    D = data["D_base"].to(device)
    best = min((pc._fit(data, grid, C, sched, True, seed + 100 * r, cfg, device)
                for r in range(RESTARTS)), key=lambda f: f["S"])
    _, a = pc._arc_weight(best, D, device)
    de = float(best["model"].delta_phys().detach().cpu()[a, 0].item())
    return de, de / (-task["drift"])


def worker(rank, world, tasks, out_dir):
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = f"cuda:{rank % torch.cuda.device_count()}"
    else:
        device = "cpu"
    cfg = pc.PRESETS["canary"]
    grid = make_grid(cfg["na"], cfg["nh"], device)
    C = cost_matrix(grid)
    sched = eps_schedule(blur=pc.BLUR, factor=0.75, n_last=30)
    for idx in range(rank, len(tasks), world):
        t = tasks[idx]
        fp = os.path.join(out_dir, f"task_{t['id']:02d}.npz")
        if os.path.exists(fp):
            continue
        de, ratio = run_task(t, grid, C, sched, device)
        np.savez(fp, id=t["id"], group=t["group"], t_ov=t["t_ov"], drift=t["drift"],
                 lam=t["lam"], steps=t["steps"], mt=t["mt"], delta_est=de, ratio=ratio)
        print(f"[w{rank}] #{t['id']:02d} {t['group']:4s} λ={t['lam']:.0e} st={t['steps']} "
              f"mt={t['mt']:.2f} t_ov={t['t_ov']:.2f} → δ̂={de:+7.1f} ratio={ratio:.3f}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_diag")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.out, exist_ok=True)
    tasks = build_tasks()
    t0 = time.time()
    print(f"[diagmp] world={args.world} tasks={len(tasks)} restarts={RESTARTS} "
          f"cuda={torch.cuda.is_available()}", flush=True)
    print(f"[diagmp] canary 基线 λ=5e-4 steps=500 mt=0.15 → 恢复率 0.515(49格实测)\n", flush=True)

    if args.world > 1 and torch.cuda.is_available():
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, tasks, args.out), nprocs=args.world, join=True)
    else:
        worker(0, 1, tasks, args.out)

    rows = []
    for t in tasks:
        fp = os.path.join(args.out, f"task_{t['id']:02d}.npz")
        if os.path.exists(fp):
            d = np.load(fp, allow_pickle=True)
            rows.append(dict(group=str(d["group"]), lam=float(d["lam"]),
                             steps=int(d["steps"]), mt=float(d["mt"]),
                             ratio=float(d["ratio"])))

    def mean_ratio(**filt):
        rs = [r["ratio"] for r in rows
              if all(abs(r[k] - v) < 1e-9 if isinstance(v, float) else r[k] == v
                     for k, v in filt.items())]
        return float(np.mean(rs)) if rs else float("nan")

    print("\n=== ① 正则扫描 (steps=500, mt=0.15) — λ 越大 ratio 越低?(平方罚拽δ) ===", flush=True)
    for lam in [0.0, 1e-4, 5e-4, 2e-3]:
        print(f"  λ={lam:.0e}: mean ratio = {mean_ratio(group='reg', lam=lam, steps=500):.3f}",
              flush=True)
    print("=== ② 收敛检验 (steps=1500) — δ̂ 是否爬向真值? ===", flush=True)
    for lam in [0.0, 5e-4]:
        print(f"  λ={lam:.0e} steps=1500: mean ratio = "
              f"{mean_ratio(group='conv', lam=lam, steps=1500):.3f}", flush=True)
    print("=== ③ mixing 对照 (λ=0, steps=1500) — 简并根源? ===", flush=True)
    mt0 = mean_ratio(group="mix", mt=0.0)
    mt1 = mean_ratio(group="mix", mt=0.15)
    print(f"  mt=0.00 常数权重  : mean ratio = {mt0:.3f}", flush=True)
    print(f"  mt=0.15 canary设定: mean ratio = {mt1:.3f}", flush=True)

    best = mean_ratio(group="conv", lam=0.0, steps=1500)
    print(f"\n最佳配置(λ=0, steps=1500)平均恢复率 = {best:.3f}", flush=True)
    if best > 0.85:
        v = "ARTIFACT — 欠估主要来自正则/未收敛;canary'欠估一半'作废,改 λ/steps 重跑 canary"
    elif best > 0.65:
        v = "PARTIAL — 部分 artifact;须用最佳配置重跑 canary 再下结论"
    else:
        v = "PHYSICAL — 与正则/步数无关,'漂移幅度与 mixing 简并'成立,据此设计全量"
    print(f"VERDICT: {v}", flush=True)
    if np.isfinite(mt0) and np.isfinite(mt1) and (mt0 - mt1) > 0.20:
        print("ROOT-CAUSE: 常数 mixing 恢复率显著更高 → **简并根源=mixing 趋势**(写进论文)",
              flush=True)
    print(f"[done] {args.out}/ wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
