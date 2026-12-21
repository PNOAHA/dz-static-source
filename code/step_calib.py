"""step_calib.py — 标定 mixdrift 该用多少 steps,让 mt=0(可识别情形)的 drift 恢复率收敛到 ~1.0。

背景:诊断证 mt=0 steps=1500 → 恢复率 1.04,但没测 steps=500(mixdrift canary 档默认值)。
tiny(steps=180)下 mt=0 只 0.68 → 疑 steps 不足。本脚本在 canary grid(64×16)下扫:
  mt ∈ {0.0, 0.30} × steps ∈ {500, 1000, 1500}   δ=400 固定,t_ov=0.30,restart 2,FULL only
读法:
  * mt=0 的 ratio 随 steps 爬到平台(~1.0)在哪个 steps → mixdrift 就用那个 steps。
  * mt=0.30 应 steps-无关(简并卡住,~0.4-0.5) → 印证大 mt 不需要高 steps。
若 mt=0 到 steps=1500 才 ~1.0 而 500 还差很多 → mixdrift 用按 mt 自适应 steps(见输出建议)。

4 卡,~15-20min。跑法:
  cd /private/battery1 && nohup python -u step_calib.py --world 4 > calib.log 2>&1 &
依赖 phase_canary.py + tvw_common.py + phase_mixdrift.py(借 gen)。
"""
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np
import torch

import phase_canary as pc
import phase_mixdrift as pm
from tvw_common import cost_matrix, eps_schedule, make_grid

DRIFT = 400.0
T_OV = 0.30
RESTARTS = 2
MTS = [0.0, 0.30]
STEPS = [500, 1000, 1500]
NA, NH = 64, 16


def build():
    return [dict(id=i, mt=mt, steps=st)
            for i, (mt, st) in enumerate((mt, st) for mt in MTS for st in STEPS)]


def run(mt, steps, grid, C, sched, device, seed=777):
    pc.LAM_DRIFT = pm.LAM_DRIFT
    cfg = dict(pc.PRESETS["canary"]); cfg["steps"] = steps; cfg["restarts"] = RESTARTS
    data = pm.gen(T_OV, DRIFT, grid, cfg, seed, mt)
    D = data["D_base"].to(device)
    bf = min((pc._fit(data, grid, C, sched, True, seed + 100 * r, cfg, device)
              for r in range(RESTARTS)), key=lambda f: f["S"])
    _, a = pc._arc_weight(bf, D, device)
    de = float(bf["model"].delta_phys().detach().cpu()[a, 0].item())
    return de, de / (-DRIFT)


def worker(rank, world, tasks, out):
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = f"cuda:{rank % torch.cuda.device_count()}"
    else:
        device = "cpu"
    grid = make_grid(NA, NH, device)
    C = cost_matrix(grid)
    sched = eps_schedule(blur=pc.BLUR, factor=0.75, n_last=30)
    for idx in range(rank, len(tasks), world):
        t = tasks[idx]
        fp = os.path.join(out, f"calib_{t['id']:02d}.npz")
        if os.path.exists(fp):
            continue
        de, ratio = run(t["mt"], t["steps"], grid, C, sched, device)
        np.savez(fp, mt=t["mt"], steps=t["steps"], delta_est=de, ratio=ratio)
        print(f"[w{rank}] mt={t['mt']:.2f} steps={t['steps']:4d} → δ̂={de:+7.1f} ratio={ratio:.3f}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_calib")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.out, exist_ok=True)
    tasks = build()
    t0 = time.time()
    print(f"[calib] world={args.world} tasks={len(tasks)} grid={NA}x{NH} δ={DRIFT} "
          f"restarts={RESTARTS} cuda={torch.cuda.is_available()}", flush=True)

    if args.world > 1 and torch.cuda.is_available():
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, tasks, args.out), nprocs=args.world, join=True)
    else:
        worker(0, 1, tasks, args.out)

    R = {}
    for t in tasks:
        fp = os.path.join(args.out, f"calib_{t['id']:02d}.npz")
        if os.path.exists(fp):
            d = np.load(fp)
            R[(float(d["mt"]), int(d["steps"]))] = float(d["ratio"])

    print("\n=== ratio 表 (行=mt, 列=steps) ===", flush=True)
    hdr = "  mt \\ steps | " + " ".join(f"{s:>7d}" for s in STEPS)
    print(hdr, flush=True)
    for mt in MTS:
        row = " ".join(f"{R.get((mt, s), float('nan')):7.3f}" for s in STEPS)
        print(f"  {mt:9.2f} | {row}", flush=True)

    r0 = {s: R.get((0.0, s), float("nan")) for s in STEPS}
    r3 = {s: R.get((0.30, s), float("nan")) for s in STEPS}
    print("\n=== 建议 ===", flush=True)
    best_step = None
    for s in STEPS:
        if r0[s] >= 0.90:
            best_step = s; break
    if best_step:
        print(f"  mt=0 在 steps={best_step} 已达 ratio={r0[best_step]:.2f}(≥0.90) "
              f"→ mixdrift 用 steps={best_step}", flush=True)
    elif r0[STEPS[-1]] >= 0.90:
        print(f"  mt=0 到 steps={STEPS[-1]} 才达 {r0[STEPS[-1]]:.2f} → mixdrift 用 steps={STEPS[-1]}",
              flush=True)
    else:
        print(f"  ⚠ mt=0 到 steps={STEPS[-1]} 仍只 {r0[STEPS[-1]]:.2f}(<0.90) → 需更高 steps 或"
              f"按 mt 自适应(mt=0 行用高 steps,大 mt 行用 500)", flush=True)
    d3 = max(r3.values()) - min(r3.values())
    print(f"  mt=0.30 跨 steps 变化={d3:+.3f} "
          f"({'steps-无关,简并卡住(符合预期)' if abs(d3) < 0.1 else '仍随 steps 变,注意'})",
          flush=True)
    print(f"[done] {args.out}/ wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
