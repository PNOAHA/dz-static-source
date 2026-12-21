"""anchor_test.py — mt=0 锚点归因:0.669 是"真·部分可识别"还是我的正则/优化造成的?

【为什么重要(可能翻转结论)】
重复实验(R=16)给 mt=0 均值 **0.669**,据此判 PARTIAL("即便 mixing 恒定也只能部分恢复")。
但漂移正则是 λ·‖δ_norm‖²:δ=400 时把 δ̂ 从 400 拉到 268(=0.67)可省约 4% 的 S。
**若似然在 δ 方向平坦(弱可识别),这 4% 足以把估计拖下来** → 那 0.669 就是正则伪影,
真实故事应为"mixing 恒定→可识别、时变→不可识别",第一结果表述要翻转。
若 λ=0 后仍 ~0.67,则似然本身平,PARTIAL 成立、结论不动。

【设计:配对因子实验】δ=400、t_ov=0.30、steps=500、grid 64×16 全程固定。
  baseline: mt=0, λ=5e-4, r=2   ← **不重跑**,从 out_rep/ 已有 R=16 数据按种子配对取用
  A       : mt=0, λ=0,    r=2   ← 单独隔离 λ 效应
  B       : mt=0, λ=5e-4, r=6   ← 单独隔离 restart 效应
  C       : mt=0, λ=0,    r=6   ← 两者齐上(最优配置)
  D       : mt=0.15, λ=0, r=6   ← 对照:最优配置下 mt 间差距是否仍在
R=12 种子/条件,且**与 baseline 用完全相同的种子**(90000+7r / 93000+7r)→ 配对比较、功效高。
共 12×(2+6+6+6)=240 fits,4 卡约 2 h。

【预注册判据】
  C ≥ 0.85                    → ANCHOR-RECOVERED:0.669 是伪影,identifiability 主张可升级,
                                 须用最优配置重跑 ratio(mt) 全曲线
  C < 0.85 且 C−baseline > 0.10 → PARTIAL-ARTIFACT:部分是伪影但天花板仍在,表述折中
  C − baseline ≤ 0.10          → CEILING-REAL:0.669 是真的,PARTIAL 结论不动
跑法: cd /private/battery1 && nohup python -u anchor_test.py --world 4 > anchor.log 2>&1 &
依赖同目录 phase_canary.py + phase_mixdrift.py + tvw_common.py + 已有 out_rep/。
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

R = 12
DRIFT = 400.0
T_OV = 0.30
STEPS = 500
NA, NH = 64, 16
LAM_BASE = 5e-4

# (名称, mt, lam, restarts, 种子基址)  —— 种子基址与 mt_replicates 一致以便配对
CONDS = [
    ("A_lam0_r2",   0.00, 0.0,      2, 90000),
    ("B_lam5e4_r6", 0.00, LAM_BASE, 6, 90000),
    ("C_lam0_r6",   0.00, 0.0,      6, 90000),
    ("D_mt15_r6",   0.15, 0.0,      6, 93000),
]


def build():
    return [dict(id=ci * 100 + r, cond=name, mt=mt, lam=lam, restarts=rs,
                 rep=r, seed=base + r * 7)
            for ci, (name, mt, lam, rs, base) in enumerate(CONDS) for r in range(R)]


def run(mt, lam, restarts, seed, grid, C, sched, device):
    pc.LAM_DRIFT = lam
    cfg = dict(pm.PRESETS["canary"]); cfg["steps"] = STEPS; cfg["restarts"] = restarts
    data = pm.gen(T_OV, DRIFT, grid, cfg, seed, mt)
    D = data["D_base"].to(device)
    best = min((pc._fit(data, grid, C, sched, True, seed + 100 * k, cfg, device)
                for k in range(restarts)), key=lambda f: f["S"])
    _, a = pc._arc_weight(best, D, device)
    de = float(best["model"].delta_phys().detach().cpu()[a, 0].item())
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
        fp = os.path.join(out, f"anch_{t['id']:05d}.npz")
        if os.path.exists(fp):
            continue
        de, ratio = run(t["mt"], t["lam"], t["restarts"], t["seed"], grid, C, sched, device)
        np.savez(fp, cond=t["cond"], mt=t["mt"], lam=t["lam"], restarts=t["restarts"],
                 rep=t["rep"], seed=t["seed"], delta_est=de, ratio=ratio)
        print(f"[w{rank}] {t['cond']:12s} rep={t['rep']:02d} seed={t['seed']} "
              f"→ δ̂={de:+7.1f} ratio={ratio:.3f}", flush=True)


def load_baseline(rep_dir, seeds):
    """从 mt_replicates 的 out_rep/ 按种子取 baseline(mt=0, λ=5e-4, r=2)。"""
    got = {}
    if not os.path.isdir(rep_dir):
        return got
    for fn in os.listdir(rep_dir):
        if not fn.startswith("rep_") or not fn.endswith(".npz"):
            continue
        d = np.load(os.path.join(rep_dir, fn))
        if "mt" not in d.files or "seed" not in d.files:
            continue          # 跳过 rep_result.npz 这类合并文件(无逐次字段)
        if abs(float(d["mt"])) < 1e-9:
            got[int(d["seed"])] = float(d["ratio"])
    return {s: got[s] for s in seeds if s in got}


def figure(stats, base_pair, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["baseline\n(lam=5e-4,r=2)"] + [c[0] for c in CONDS]
    means = [np.mean(base_pair)] + [stats[c[0]]["mean"] for c in CONDS]
    ses = [np.std(base_pair, ddof=1) / np.sqrt(len(base_pair))] + \
          [stats[c[0]]["se"] for c in CONDS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    colors = ["0.6", "C0", "C1", "C2", "C3"]
    ax.bar(range(len(names)), means, yerr=[3 * s for s in ses], capsize=4, color=colors)
    ax.axhline(0.85, color="k", ls="--", lw=0.9, label="0.85 threshold")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("drift recovery ratio")
    ax.set_title("mt=0 anchor attribution (D = mt 0.15 control)")
    ax.legend(fontsize=8)
    ax = axes[1]
    for i, c in enumerate(CONDS[:3]):
        d = stats[c[0]]["paired_delta"]
        if d is not None and len(d):
            ax.scatter([i] * len(d), d, s=18, alpha=0.6, color=f"C{i}")
            ax.errorbar([i], [np.mean(d)], yerr=[3 * np.std(d, ddof=1) / np.sqrt(len(d))],
                        fmt="o", color="k", capsize=4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([c[0] for c in CONDS[:3]], fontsize=8)
    ax.set_ylabel("paired delta vs baseline (same seeds)")
    ax.set_title("per-seed improvement over baseline")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_anchor.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_anchor")
    ap.add_argument("--rep-dir", default="out_rep")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.out, exist_ok=True)
    tasks = build()
    t0 = time.time()
    print(f"[anchor] world={args.world} tasks={len(tasks)} R={R} delta={DRIFT} "
          f"steps={STEPS} cuda={torch.cuda.is_available()}", flush=True)
    for name, mt, lam, rs, base in CONDS:
        print(f"    {name:12s}: mt={mt:.2f} lam={lam:.0e} restarts={rs}", flush=True)

    if args.world > 1 and torch.cuda.is_available():
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, tasks, args.out), nprocs=args.world, join=True)
    else:
        worker(0, 1, tasks, args.out)

    res = {c[0]: {} for c in CONDS}
    for t in tasks:
        fp = os.path.join(args.out, f"anch_{t['id']:05d}.npz")
        if os.path.exists(fp):
            d = np.load(fp)
            res[str(d["cond"])][int(d["seed"])] = float(d["ratio"])

    seeds0 = [90000 + r * 7 for r in range(R)]
    base_map = load_baseline(args.rep_dir, seeds0)
    base_pair = np.array([base_map[s] for s in seeds0 if s in base_map])

    lines = [f"H 线 mt=0 锚点归因报告  R={R}  delta={DRIFT:.0f} Ma  steps={STEPS}  "
             f"wall={time.time()-t0:.0f}s", ""]
    if len(base_pair):
        lines.append(f"  baseline (mt=0, lam=5e-4, r=2, 取自 out_rep 同种子): "
                     f"mean={base_pair.mean():.3f} n={len(base_pair)}")
    stats = {}
    for name, mt, lam, rs, base in CONDS:
        m = res[name]
        seeds = [base + r * 7 for r in range(R)]
        v = np.array([m[s] for s in seeds if s in m])
        if len(v) == 0:
            continue
        mu, sd = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        se = sd / np.sqrt(len(v)) if len(v) > 1 else float("nan")
        pd_ = None
        if mt == 0.0 and len(base_pair):
            common = [s for s in seeds if s in m and s in base_map]
            pd_ = np.array([m[s] - base_map[s] for s in common])
        stats[name] = {"mean": mu, "sd": sd, "se": se, "n": len(v), "paired_delta": pd_}
        extra = ""
        if pd_ is not None and len(pd_) > 1:
            pse = pd_.std(ddof=1) / np.sqrt(len(pd_))
            extra = (f"   配对Δ vs baseline = {pd_.mean():+.3f} ± {pse:.3f} "
                     f"({pd_.mean()/pse if pse > 0 else float('nan'):+.1f} SE)")
        lines.append(f"  {name:12s} (mt={mt:.2f} lam={lam:.0e} r={rs}): "
                     f"mean={mu:.3f} sd={sd:.3f} se={se:.3f} n={len(v)}{extra}")

    c = stats.get("C_lam0_r6", {}).get("mean", float("nan"))
    b = float(base_pair.mean()) if len(base_pair) else float("nan")
    d15 = stats.get("D_mt15_r6", {}).get("mean", float("nan"))
    lines += ["", f"最优配置 C(λ=0,r=6) mean = {c:.3f}   baseline = {b:.3f}   "
                  f"提升 = {c-b:+.3f}",
              f"最优配置下 mt=0 vs mt=0.15 差距 = {c:.3f} − {d15:.3f} = {c-d15:+.3f}"]
    if c >= 0.85:
        v = ("ANCHOR-RECOVERED — 0.669 是正则/优化伪影;mt=0 实为高度可识别。"
             "identifiability 主张可升级,须用 λ=0,r=6 重跑 ratio(mt) 全曲线")
    elif c - b > 0.10:
        v = ("PARTIAL-ARTIFACT — 部分是伪影(提升>0.10)但仍未达 0.85 天花板;"
             "表述折中:报告最优配置数值并说明正则贡献")
    else:
        v = ("CEILING-REAL — 去正则+加 restart 均无实质改善,0.669 是似然本身的平坦造成的;"
             "PARTIAL 结论不动,可放心按'相对可识别性'写")
    lines.append(f"VERDICT: {v}")
    report = "\n".join(lines)
    print("\n" + report, flush=True)
    with open(os.path.join(args.out, "anchor_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    if len(base_pair) and stats:
        figure(stats, base_pair, args.out)
    np.savez(os.path.join(args.out, "anchor_result.npz"),
             baseline=base_pair, **{k: np.array([v for v in res[k].values()]) for k in res})
    print(f"\n[done] {args.out}/ wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
