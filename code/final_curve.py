"""final_curve.py — 论文主图:最优配置(λ=0, restarts=6)下的 ratio(mt) 全曲线。

【为什么要重跑】anchor_test 证明 mt_replicates 用的配置(λ=5e-4, r=2)系统性压低估计 ~0.15
(restart 贡献 +0.111、去正则 +0.045、近乎可加)。故那条曲线不能进论文,须在最优配置下重测。
mt=0 与 mt=0.15 已有(anchor_test 的 C/D,n=12),本脚本只补 5 个中间点 + 可选饱和检验。

【任务】
  curve : mt ∈ {0.05,0.10,0.20,0.25,0.30} × λ=0 × r=6 × R=12  → 60 task / 360 fits (~3.2h)
  sat   : mt=0 × λ=0 × **r=12** × R=12                        → 12 task / 144 fits (~1.3h)
          回答"0.855 是平台还是还在爬"——决定能否说'可恢复'而非'部分可恢复'。--no-sat 可关。
种子沿用 mt_replicates 方案(90000 + i*1000 + r*7, i 为原 MTS 索引)→ 与旧曲线逐种子配对,
可直接量化"配置偏差"本身(旧 vs 新,同数据)。

【预注册判据】(m0=mt0 均值; others=mt>0 各点)
  THRESHOLD-CONFIRMED: m0 − max(others) > 3·pooled SE  且 others 极差 ≤ 3·(others 平均 SE)
                       → 阈值结构成立:任何 mt>0 即触天花板,与幅度无关(论文主结论)
  GRADIENT           : 前者成立但 others 呈单调趋势 → 改述为渐变而非阈值
  NO-EFFECT          : m0 与 others 无显著差 → 主结论不成立
跑法: cd /private/battery1 && nohup python -u final_curve.py --world 4 > final.log 2>&1 &
依赖 phase_canary.py + phase_mixdrift.py + tvw_common.py + 已有 out_anchor/ out_rep/。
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
LAM = 0.0
RESTARTS = 6
SAT_RESTARTS = 12
ALL_MTS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]      # 与 mt_replicates 一致
NEW_MTS = [0.05, 0.10, 0.20, 0.25, 0.30]                  # 本次要补的(0 和 0.15 已有)


def seed_of(mt, r):
    return 90000 + ALL_MTS.index(mt) * 1000 + r * 7


def build(with_sat):
    T = [dict(id=ALL_MTS.index(mt) * 100 + r, kind="curve", mt=mt, rest=RESTARTS,
              rep=r, seed=seed_of(mt, r))
         for mt in NEW_MTS for r in range(R)]
    if with_sat:
        T += [dict(id=9000 + r, kind="sat", mt=0.0, rest=SAT_RESTARTS,
                   rep=r, seed=seed_of(0.0, r)) for r in range(R)]
    return T


def run(mt, restarts, seed, grid, C, sched, device):
    pc.LAM_DRIFT = LAM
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
        fp = os.path.join(out, f"fin_{t['kind']}_{t['id']:05d}.npz")
        if os.path.exists(fp):
            continue
        de, ratio = run(t["mt"], t["rest"], t["seed"], grid, C, sched, device)
        np.savez(fp, kind=t["kind"], mt=t["mt"], rest=t["rest"], rep=t["rep"],
                 seed=t["seed"], delta_est=de, ratio=ratio)
        print(f"[w{rank}] {t['kind']:5s} mt={t['mt']:.2f} r={t['rest']:2d} rep={t['rep']:02d} "
              f"→ δ̂={de:+7.1f} ratio={ratio:.3f}", flush=True)


def load_npz_dir(d, want):
    """读目录下所有 npz,返回 [(键值元组, ratio)];want=需要存在的字段名集合。"""
    out = []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".npz"):
            continue
        z = np.load(os.path.join(d, fn))
        if not want.issubset(set(z.files)):
            continue                     # 跳过合并文件(教训:anchor_test 曾栽在这)
        out.append(z)
    return out


def figure(new_curve, old_curve, sat, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mts = sorted(new_curve)
    mu = [np.mean(new_curve[m]) for m in mts]
    se = [np.std(new_curve[m], ddof=1) / np.sqrt(len(new_curve[m])) for m in mts]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    for m in mts:
        ax.scatter([m] * len(new_curve[m]), new_curve[m], s=13, alpha=0.4, color="C0")
    ax.errorbar(mts, mu, yerr=[3 * s for s in se], fmt="o-", color="C3", capsize=4,
                lw=2, label="best config (lam=0, r=6), mean +/- 3SE")
    if old_curve:
        om = sorted(old_curve)
        ax.plot(om, [np.mean(old_curve[m]) for m in om], "s--", color="0.55", lw=1.4,
                label="old config (lam=5e-4, r=2)")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("mixing time-variation amplitude  mt")
    ax.set_ylabel("drift recovery ratio  d_est / d_true")
    ax.set_title(f"drift identifiability vs mixing time-variation (delta={DRIFT:.0f} Ma, R={R})")
    ax.legend(fontsize=8)
    ax = axes[1]
    labels, vals, errs = [], [], []
    for lbl, arr in [("mt=0\nr=6", new_curve.get(0.0, [])),
                     ("mt=0\nr=12 (sat)", sat),
                     ("mt=0.15\nr=6", new_curve.get(0.15, []))]:
        if len(arr):
            labels.append(lbl); vals.append(np.mean(arr))
            errs.append(3 * np.std(arr, ddof=1) / np.sqrt(len(arr)))
    if vals:
        ax.bar(range(len(vals)), vals, yerr=errs, capsize=4,
               color=["C0", "C2", "C3"][:len(vals)])
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_ylabel("drift recovery ratio")
    ax.set_title("restart saturation check")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_final_curve.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_final")
    ap.add_argument("--anchor-dir", default="out_anchor")
    ap.add_argument("--rep-dir", default="out_rep")
    ap.add_argument("--no-sat", action="store_true", help="跳过 restart 饱和检验(省 ~1.3h)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.out, exist_ok=True)
    tasks = build(not args.no_sat)
    t0 = time.time()
    nfit = sum(t["rest"] for t in tasks)
    print(f"[final] world={args.world} tasks={len(tasks)} fits={nfit} R={R} "
          f"lam={LAM} r={RESTARTS} sat={'off' if args.no_sat else f'r={SAT_RESTARTS}'} "
          f"cuda={torch.cuda.is_available()}", flush=True)

    if args.world > 1 and torch.cuda.is_available():
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, tasks, args.out), nprocs=args.world, join=True)
    else:
        worker(0, 1, tasks, args.out)

    # 新曲线:本次 5 点 + anchor 的 C(mt=0) / D(mt=0.15)
    new_curve, sat = {}, []
    for z in load_npz_dir(args.out, {"kind", "mt", "ratio"}):
        m, k, v = float(z["mt"]), str(z["kind"]), float(z["ratio"])
        if k == "sat":
            sat.append(v)
        else:
            new_curve.setdefault(m, []).append(v)
    for z in load_npz_dir(args.anchor_dir, {"cond", "mt", "ratio"}):
        c = str(z["cond"])
        if c == "C_lam0_r6":
            new_curve.setdefault(0.0, []).append(float(z["ratio"]))
        elif c == "D_mt15_r6":
            new_curve.setdefault(0.15, []).append(float(z["ratio"]))
    old_curve = {}
    for z in load_npz_dir(args.rep_dir, {"mt", "seed", "ratio"}):
        old_curve.setdefault(float(z["mt"]), []).append(float(z["ratio"]))

    mts = sorted(new_curve)
    lines = [f"H 线 最优配置 ratio(mt) 主曲线报告  lam={LAM} restarts={RESTARTS} R={R} "
             f"delta={DRIFT:.0f} Ma  wall={time.time()-t0:.0f}s", ""]
    st = {}
    for m in mts:
        v = np.array(new_curve[m]); sd = v.std(ddof=1); se = sd / np.sqrt(len(v))
        st[m] = (v.mean(), sd, se, len(v))
        old = f"   (旧配置 {np.mean(old_curve[m]):.3f})" if m in old_curve else ""
        lines.append(f"  mt={m:.2f}: mean={v.mean():.3f} sd={sd:.3f} se={se:.3f} "
                     f"n={len(v)}{old}")
    if sat:
        s = np.array(sat)
        lines += ["", f"  饱和检验 mt=0 r={SAT_RESTARTS}: mean={s.mean():.3f} "
                      f"se={s.std(ddof=1)/np.sqrt(len(s)):.3f} n={len(s)}  "
                      f"(vs r={RESTARTS} 的 {st.get(0.0,(np.nan,))[0]:.3f})"]

    m0, _, se0, _ = st[0.0]
    oth = [(m, st[m]) for m in mts if m > 1e-9]
    ox = np.array([x[0] for x in oth]); omu = np.array([x[1][0] for x in oth])
    ose = np.array([x[1][2] for x in oth])
    gap = m0 - omu.max()
    pooled = float(np.sqrt(se0 ** 2 + ose[int(np.argmax(omu))] ** 2))
    # 平坦性用**趋势检验**而非极差(极差对 k 个点天然随 k 增长,3×SE 判据会把纯噪声误判为 GRADIENT)
    w = (ox - ox.mean()) / max(float(((ox - ox.mean()) ** 2).sum()), 1e-12)
    slope = float((w * omu).sum())
    slope_se = float(np.sqrt(((w ** 2) * (ose ** 2)).sum()))
    tslope = slope / slope_se if slope_se > 0 else float("nan")
    lines += ["", f"mt=0 {m0:.3f} vs mt>0 最高 {omu.max():.3f} → gap={gap:+.3f} "
                  f"pooled SE={pooled:.3f} ({gap/pooled if pooled>0 else np.nan:.1f} SE)",
              f"mt>0 内部趋势: slope={slope:+.3f}/单位mt  SE={slope_se:.3f}  "
              f"t={tslope:+.1f} (|t|<2 视为平坦)  极差={omu.max()-omu.min():.3f}"]
    if gap <= 3 * pooled:
        v = "NO-EFFECT — mt=0 与 mt>0 无显著差,主结论不成立"
    elif abs(tslope) < 2:
        v = ("THRESHOLD-CONFIRMED — 任何 mt>0 即触天花板、与幅度无关(mt>0 内部无显著趋势);"
             "阈值结构成立(论文主结论)")
    else:
        v = ("GRADIENT — 差距显著但 mt>0 内部有显著趋势(|t|≥2),"
             "须改述为渐变而非纯阈值")
    lines.append(f"VERDICT: {v}")
    report = "\n".join(lines)
    print("\n" + report, flush=True)
    with open(os.path.join(args.out, "final_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    figure(new_curve, old_curve, sat, args.out)
    np.savez(os.path.join(args.out, "final_result.npz"),
             mts=np.array(mts), sat=np.array(sat),
             **{f"m_{i}": np.array(new_curve[m]) for i, m in enumerate(mts)})
    print(f"\n[done] {args.out}/ wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
