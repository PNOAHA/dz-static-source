"""mt_replicates.py — 决定性实验:带重复的 ratio(mt) 曲线,判 identifiability 主张真伪。

【为什么需要它】
mixing×δ 相图(49格/1h51m)暴露:同一条件跨随机种子 ratio 散布 0.47–0.91(std≈0.17),
与待测效应(mt=0 行 0.645 vs mt=0.30 行 0.433,差 0.21)**同量级**。而此前所有"mt=0→~1.0"
的证据(drift_bias_mp 的 1.037/1.041、step_calib 的 0.948/0.974/0.972)**全部出自 seed=777 单一种子**。
两脚本 gen/_fit 逐行一致 → 不是 bug,是"n=1 当锚点"的统计设计缺陷。
本脚本用**每个 mt 跑 R 个独立数据种子**把实现噪声平均掉,给出带误差棒的 ratio(mt) 曲线。

【设计】δ=400(信号最强处)、t_ov=0.30 固定;mt 7 档 × R=16 独立种子 × restart 2;**只跑 FULL**
(ratio 只需 FULL,省一半算力)。7×16=112 task / 224 fits,4 卡约 2–2.5 h。

【预注册判据】(跑前写死,防事后挪门槛)
  m0=mt0 均值, m3=mt0.30 均值, se=各自标准误, pooled=sqrt(se0²+se3²)
  CONFIRMED : m0 ≥ 0.85 且 (m0-m3) > 3*pooled   → 主张成立(mt=0 近完美 + 显著衰减)
  PARTIAL   : (m0-m3) > 3*pooled 但 m0 < 0.85    → 衰减真实,但 mt=0 并非完美可识别,须改述
  REFUTED   : (m0-m3) ≤ 3*pooled                 → 无显著趋势,identifiability 主张不成立
跑法: cd /private/battery1 && nohup python -u mt_replicates.py --world 4 > rep.log 2>&1 &
依赖同目录 phase_canary.py + phase_mixdrift.py + tvw_common.py。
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

MTS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
R = 16                 # 每个 mt 的独立数据种子数
DRIFT = 400.0
T_OV = 0.30
RESTARTS = 2
NA, NH = 64, 16
STEPS = 500


def build():
    return [dict(id=i * 100 + r, mt=mt, rep=r, seed=90000 + i * 1000 + r * 7)
            for i, mt in enumerate(MTS) for r in range(R)]


def run(mt, seed, grid, C, sched, device):
    pc.LAM_DRIFT = pm.LAM_DRIFT
    cfg = dict(pm.PRESETS["canary"]); cfg["steps"] = STEPS; cfg["restarts"] = RESTARTS
    data = pm.gen(T_OV, DRIFT, grid, cfg, seed, mt)
    D = data["D_base"].to(device)
    bf = min((pc._fit(data, grid, C, sched, True, seed + 100 * k, cfg, device)
              for k in range(RESTARTS)), key=lambda f: f["S"])
    _, a = pc._arc_weight(bf, D, device)
    de = float(bf["model"].delta_phys().detach().cpu()[a, 0].item())
    return de, de / (-DRIFT)


def worker(rank, world, tasks, out):
    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = f"cuda:{rank % torch.cuda.device_count()}"
    else:
        device = "cpu"
    grid = make_grid(NA, NH, device)
    C = cost_matrix(grid)
    sched = eps_schedule(blur=pc.BLUR, factor=0.75, n_last=30)
    for idx in range(rank, len(tasks), world):
        t = tasks[idx]
        fp = os.path.join(out, f"rep_{t['id']:05d}.npz")
        if os.path.exists(fp):
            continue
        de, ratio = run(t["mt"], t["seed"], grid, C, sched, device)
        np.savez(fp, mt=t["mt"], rep=t["rep"], seed=t["seed"], delta_est=de, ratio=ratio)
        print(f"[w{rank}] mt={t['mt']:.2f} rep={t['rep']:02d} → δ̂={de:+7.1f} ratio={ratio:.3f}",
              flush=True)


def figure(mts, data, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    means = [np.mean(data[m]) for m in mts]
    ses = [np.std(data[m], ddof=1) / np.sqrt(len(data[m])) if len(data[m]) > 1 else np.nan
           for m in mts]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for i, m in enumerate(mts):
        ax.scatter([m] * len(data[m]), data[m], s=14, alpha=0.45, color="C0")
    ax.errorbar(mts, means, yerr=[3 * s for s in ses], fmt="o-", color="C3",
                capsize=4, lw=2, label="mean +/- 3 SE")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.axhline(0.5, color="0.6", ls="--", lw=0.8)
    ax.set_xlabel("mixing time-variation amplitude  mt")
    ax.set_ylabel("drift recovery ratio  d_est / d_true")
    ax.set_title(f"drift recovery vs mixing time-variation (delta={DRIFT:.0f} Ma, R={R} seeds)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.bar(range(len(mts)), [np.std(data[m], ddof=1) for m in mts], color="C0")
    ax.set_xticks(range(len(mts))); ax.set_xticklabels([f"{m:.2f}" for m in mts])
    ax.set_xlabel("mt"); ax.set_ylabel("std across seeds")
    ax.set_title("per-condition scatter (why n=1 was not enough)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_mt_replicates.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_rep")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.out, exist_ok=True)
    tasks = build()
    t0 = time.time()
    print(f"[rep] world={args.world} tasks={len(tasks)} (mt {len(MTS)} x R={R}) "
          f"delta={DRIFT} steps={STEPS} restarts={RESTARTS} cuda={torch.cuda.is_available()}",
          flush=True)

    if args.world > 1 and torch.cuda.is_available():
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, tasks, args.out), nprocs=args.world, join=True)
    else:
        worker(0, 1, tasks, args.out)

    data = {m: [] for m in MTS}
    for t in tasks:
        fp = os.path.join(args.out, f"rep_{t['id']:05d}.npz")
        if os.path.exists(fp):
            d = np.load(fp)
            data[float(d["mt"])].append(float(d["ratio"]))

    lines = [f"H 线 ratio(mt) 重复实验报告  R={R} seeds/mt  delta={DRIFT:.0f} Ma  "
             f"steps={STEPS} restarts={RESTARTS}  wall={time.time()-t0:.0f}s", ""]
    stats = {}
    for m in MTS:
        v = np.array(data[m])
        if len(v) == 0:
            continue
        mu = float(v.mean()); sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        se = sd / np.sqrt(len(v)) if len(v) > 1 else float("nan")
        stats[m] = (mu, sd, se, len(v))
        lines.append(f"  mt={m:.2f}: mean={mu:.3f}  sd={sd:.3f}  se={se:.3f}  n={len(v)}")

    m0, sd0, se0, n0 = stats[MTS[0]]
    m3, sd3, se3, n3 = stats[MTS[-1]]
    pooled = float(np.sqrt(se0 ** 2 + se3 ** 2))
    eff = m0 - m3
    lines += ["",
              f"效应: mt=0 {m0:.3f} → mt={MTS[-1]:.2f} {m3:.3f}  差={eff:+.3f}  "
              f"pooled SE={pooled:.3f}  → {eff/pooled if pooled > 0 else float('nan'):.1f} SE"]
    if eff > 3 * pooled and m0 >= 0.85:
        v = "CONFIRMED — mt=0 近完美可识别(≥0.85)且随 mt 显著衰减,identifiability 主张成立"
    elif eff > 3 * pooled:
        v = (f"PARTIAL — 衰减显著(>{3:.0f}SE)但 mt=0 仅 {m0:.2f}<0.85:"
             f"漂移幅度即使 mixing 恒定也只能部分恢复,主张须改述为'相对可识别性'")
    else:
        v = "REFUTED — 无显著衰减趋势,identifiability 主张不成立,须另寻结果"
    lines += [f"VERDICT: {v}"]
    report = "\n".join(lines)
    print("\n" + report, flush=True)
    with open(os.path.join(args.out, "rep_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    figure(MTS, data, args.out)
    np.savez(os.path.join(args.out, "rep_result.npz"),
             mts=np.array(MTS), **{f"mt_{i}": np.array(data[m]) for i, m in enumerate(MTS)})
    print(f"\n[done] {args.out}/ wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
