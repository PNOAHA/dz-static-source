"""battery2.py — H 线投稿前承重轴体检(delta 现实性 + N 采样推论)。

【为什么做这个】H 的 §0 承诺"给全行业静态源假设划一张适用域地图",但迄今全部承重
证据只有 **一个点**:K=2 / B_train=40 / n_grains=300 / t_ov=0.30 / delta=400 Ma 上的一条
ratio(mt) 曲线。审稿人必问两件事:
  (1) 真实 unroofing 漂移量级(常远小于 400 Ma)下,结论还成立吗?
      -- 已有 mixdrift 相图显示 delta=67 时 werr_gain 仅 +0.046(近零),这是真实关切。
  (2) 要多少样本 / 多少颗粒才检得出?  -- 这是地质学家真正会用的那句话。
起稿前做是补强,起稿后做是返工,见刊后被问是塌方。H 尚未成稿,故推翻风险在这里是资产。

【与 final_curve.py 的关系】算法一行未改,只是把常量换成循环:
  gen() 从 cfg 读 B_train / n_grains,所以 N 轴无需动模型;
  eval 同时跑 FULL 与 DRIFT0(照 phase_mixdrift.eval_cell),因为 werr_gain 需要 DRIFT0 对照。
  配置固定在 anchor_test 证明的最优点:LAM=0, restarts=6, R=12。

【两块】
  --axis delta : mt{0,0.15} x delta{100,200,400} x R=12          = 72 task / 864 fits
                 delta=400 是**已知结果的重跑**,兼作 sanity gate 与逐种子交叉验证。
  --axis n     : mt{0,0.15} x (B_train,n_grains){(20,300),(80,300),(40,150),(40,600)}
                 x delta=400 x R=12                              = 96 task / 1152 fits
  --axis all   : 两块都跑。建议先 delta(4 卡约 7-8 h),看过报告再决定 n。

【K 轴为什么不跑】K 增大只增加伪造漂移的自由度,故 K=2 结果是简并程度的**下界**——
这是关于下界的陈述,站得住,且省掉"mt 在 K-单纯形上如何定义"这个只有作者能拍的板。
论文按 limitation 写一句即可。

【delta=800 为什么砍掉】t_ov=0.30 下 A_center=705 Ma;delta=800 时 s=1 的中心落到 -95 Ma,
被 _sample 的物理下限 clip 在 0,跑出来是垃圾而非"更强漂移"。

【预注册判据】写死在下方 VERDICT_* 常量与 verdict_*() 里,跑前定,跑后不许改。
  这条纪律在本线救过四次场(n=1 锚点 / seed=777 / best-of-k 掩盖多峰 / anchor 配置反转),
  每一次都推翻了一个已写进留痕的"定案"。

跑法:
  cd /private/battery1 && nohup python -u battery2.py --axis delta --world 4 > b2_delta.log 2>&1 &
  本地 CPU 冒烟: python battery2.py --axis delta --preset tiny --world 1
依赖: phase_canary.py + phase_mixdrift.py + tvw_common.py(同目录);
      out_anchor/ 存在则自动做 delta=400 的逐种子交叉验证(缺失不阻塞)。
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

# ----------------------------------------------------------------- 预注册常量
R = 12                      # 每 config 独立种子数。血的教训:单格实现噪声 sd 可达 0.17,
                            # 与效应同量级;n=1 的漂亮数字在本线连续误导过四轮。
LAM = 0.0                   # anchor_test: 去正则 +0.045
RESTARTS = 6                # anchor_test: restart +0.111(是正则贡献的 2.5 倍);r=12 已验饱和
T_OV = 0.30
STEPS = 500                 # step_calib: mt=0 在 500 步即达 0.948,1000/1500 无收益
NA, NH = 64, 16

MTS = [0.0, 0.15]           # 只要两端:mt=0(可识别)与 mt=0.15(已知天花板)
DELTAS = [100.0, 200.0, 400.0]           # 400 = 已知结果重跑,兼 sanity gate
NCONFIGS = [(20, 300), (80, 300), (40, 150), (40, 600)]   # (B_train, n_grains)
BASE_B, BASE_G = 40, 300    # 基准 = 已有锚点,不重跑(delta 块的 400 档即是)
ANCHOR_DELTA = 400.0

# ---- axis floor(2026-08-01 追加,先例审查判定"接近必须") ----
# (a) δ=0 灵活性地板:λ=0 时**时变模型是静态模型的无惩罚超集**(参数更多、无正则),
#     故真实漂移为零时 werr_gain 仍可能因拟合噪声而为正。没有这个锚点,
#     块一的 0.180/0.447/0.638 **绝对水平不可解释**,而"忽略漂移会系统性损害权重估计"
#     这条已定稿主结论恰恰是绝对水平的陈述。更要命:该地板随 B/n 变化(过拟合随样本量下降),
#     可能**同时**制造 B 轴平台与 n 轴非单调 ⇒ 块二两条新主张有可能是同一伪影的两个投影。
#     ⚠ 旧配置(λ=5e-4,r=2)的 mixdrift 相图 δ=0 列均值 = −0.006(近零),但 λ=0 未测。
FLOOR_DELTA = 0.0
# (b) 低 n 锚点:块二最低档 n=150 已在 Saylor 2019 的 >150–225 门槛线上、Vermeesch 117 之上、
#     Sundell&Saylor n<100 危险区之外——"只在大家早就同意够用的区间里扫然后宣布多测没用"
#     会被判为指标缺陷而非问题性质。补 n=75 可把"测不到差异"升级为"定位了拐点"。
FLOOR_NGRAIN = 75

# 与 final_curve.py / mt_replicates.py 同一种子族,使 delta=400 档可逐种子配对交叉验证
ALL_MTS_REF = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

# 预注册阈值
SIG_SE = 3.0                # 显著性:效应 > SIG_SE * pooled SE
IDENT_GAP_REF = 0.281       # final_curve 实测 gap(mt=0 vs mt>0 最高),仅作报告参照
COST_GAIN_MIN = 0.0         # 代价律成立 = werr_gain 显著大于 0


def seed_of(mt, delta, b_train, n_grains, r):
    """delta=400 且 N 为基准时退化为 final_curve 的种子,便于交叉验证。"""
    base = 90000 + ALL_MTS_REF.index(mt) * 1000 + r * 7
    if abs(delta - ANCHOR_DELTA) < 1e-6 and b_train == BASE_B and n_grains == BASE_G:
        return base
    return base + int(round(delta)) * 13 + b_train * 101 + n_grains * 7


def build(axis):
    T = []
    if axis in ("delta", "all"):
        for mt in MTS:
            for d in DELTAS:
                for r in range(R):
                    T.append(dict(kind="delta", mt=mt, delta=d, b=BASE_B, g=BASE_G, rep=r,
                                  seed=seed_of(mt, d, BASE_B, BASE_G, r)))
    if axis in ("n", "all"):
        for mt in MTS:
            for (b, g) in NCONFIGS:
                for r in range(R):
                    T.append(dict(kind="n", mt=mt, delta=ANCHOR_DELTA, b=b, g=g, rep=r,
                                  seed=seed_of(mt, ANCHOR_DELTA, b, g, r)))
    if axis in ("floor", "all"):
        for mt in MTS:                       # (a) δ=0 灵活性地板
            for r in range(R):
                T.append(dict(kind="floor0", mt=mt, delta=FLOOR_DELTA, b=BASE_B, g=BASE_G,
                              rep=r, seed=seed_of(mt, FLOOR_DELTA, BASE_B, BASE_G, r)))
        for mt in MTS:                       # (b) 低 n 锚点(δ=400)
            for r in range(R):
                T.append(dict(kind="lown", mt=mt, delta=ANCHOR_DELTA, b=BASE_B, g=FLOOR_NGRAIN,
                              rep=r, seed=seed_of(mt, ANCHOR_DELTA, BASE_B, FLOOR_NGRAIN, r)))
    for i, t in enumerate(T):
        t["id"] = i
    return T


def run_one(t, grid, C, sched, device, steps, restarts):
    """照 phase_mixdrift.eval_cell:FULL 与 DRIFT0 各 restarts 次取最优。"""
    pc.LAM_DRIFT = LAM
    cfg = dict(pm.PRESETS["canary"])
    cfg.update(steps=steps, restarts=restarts, B_train=t["b"], n_grains=t["g"])
    data = pm.gen(T_OV, t["delta"], grid, cfg, t["seed"], t["mt"])
    D = data["D_base"].to(device)
    bf = min((pc._fit(data, grid, C, sched, True, t["seed"] + 100 * k, cfg, device)
              for k in range(restarts)), key=lambda f: f["S"])
    bd = min((pc._fit(data, grid, C, sched, False, t["seed"] + 50 + 100 * k, cfg, device)
              for k in range(restarts)), key=lambda f: f["S"])
    w_true = data["w_true"].numpy()
    wf, a = pc._arc_weight(bf, D, device)
    wd, _ = pc._arc_weight(bd, D, device)
    werr_full = float(np.mean(np.abs(wf - w_true)))
    werr_d0 = float(np.mean(np.abs(wd - w_true)))
    gain = (werr_d0 - werr_full) / max(werr_d0, 1e-6)
    de = float(bf["model"].delta_phys().detach().cpu()[a, 0].item())
    # δ=0 时恢复率无定义(除零);该档只用 werr_gain 读"灵活性地板",ratio 记 NaN
    ratio = de / (-t["delta"]) if abs(t["delta"]) > 1e-6 else float("nan")
    return dict(delta_est=de, ratio=ratio, werr_full=werr_full,
                werr_d0=werr_d0, werr_gain=gain)


def worker(rank, world, tasks, out, steps, restarts):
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
        fp = os.path.join(out, f"b2_{t['kind']}_{t['id']:05d}.npz")
        if os.path.exists(fp):
            continue
        res = run_one(t, grid, C, sched, device, steps, restarts)
        np.savez(fp, kind=t["kind"], mt=t["mt"], delta=t["delta"], b=t["b"], g=t["g"],
                 rep=t["rep"], seed=t["seed"], **res)
        print(f"[w{rank}] {t['kind']:5s} mt={t['mt']:.2f} d={t['delta']:.0f} "
              f"B={t['b']:3d} n={t['g']:3d} rep={t['rep']:02d} -> "
              f"ratio={res['ratio']:.3f} gain={res['werr_gain']:+.3f}", flush=True)


def load_dir(d, want):
    """读目录下所有 npz。两类文件必须容错跳过,否则 reduce 会在收尾阶段整个崩掉:
      (a) 合并文件(字段不全)——anchor_test 曾栽在这;
      (b) **截断/损坏的 npz**——若同一 out 目录被两个进程并发写(例如作业误提交两次),
          np.savez 写到一半被覆写就会留下坏文件,np.load 直接抛异常。
    坏文件在此只跳过并告警,不静默删除;删了要重算,该由人决定。"""
    out, broken = [], []
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".npz"):
            continue
        try:
            z = np.load(os.path.join(d, fn))
            files = set(z.files)
        except Exception as e:
            broken.append((fn, type(e).__name__))
            continue
        if want.issubset(files):            # 跳过合并文件
            out.append(z)
    if broken:
        print(f"[warn] {d}/ 有 {len(broken)} 个损坏 npz 已跳过(删掉后重跑本脚本即可补齐):",
              flush=True)
        for fn, e in broken[:10]:
            print(f"        {fn}  ({e})", flush=True)
    return out


def _stat(v):
    v = np.asarray(v, dtype=float)
    n = len(v)
    sd = v.std(ddof=1) if n > 1 else float("nan")
    return v.mean(), sd, (sd / np.sqrt(n) if n > 1 else float("nan")), n


def verdict_delta(cells, lines):
    """cells[(mt,delta)] = dict(ratio=[...], gain=[...])"""
    lines += ["", "=" * 68, "AXIS delta — 结论在小漂移下是否仍成立", "=" * 68]
    ident_ok, cost_ok, anchor_ok = {}, {}, None
    for d in DELTAS:
        r0 = cells.get((0.0, d), {}).get("ratio", [])
        r15 = cells.get((0.15, d), {}).get("ratio", [])
        g_all = (cells.get((0.0, d), {}).get("gain", []) +
                 cells.get((0.15, d), {}).get("gain", []))
        if not (len(r0) > 1 and len(r15) > 1 and len(g_all) > 1):
            lines.append(f"  delta={d:.0f}: 数据不足,跳过")
            continue
        m0, _, se0, n0 = _stat(r0)
        m15, _, se15, n15 = _stat(r15)
        gap = m0 - m15
        pooled = float(np.sqrt(se0 ** 2 + se15 ** 2))
        gm, _, gse, gn = _stat(g_all)
        ident_ok[d] = gap > SIG_SE * pooled
        cost_ok[d] = (gm - COST_GAIN_MIN) > SIG_SE * gse
        if abs(d - ANCHOR_DELTA) < 1e-6:
            anchor_ok = ident_ok[d]
        lines.append(
            f"  delta={d:6.0f}:  ratio mt=0 {m0:.3f}+/-{se0:.3f} (n={n0})   "
            f"mt=0.15 {m15:.3f}+/-{se15:.3f} (n={n15})")
        lines.append(
            f"              gap={gap:+.3f}  pooledSE={pooled:.3f}  "
            f"= {gap/pooled if pooled>0 else float('nan'):.1f} SE   "
            f"[{'可识别性成立' if ident_ok[d] else '不显著'}]")
        lines.append(
            f"              werr_gain={gm:+.3f}+/-{gse:.3f} (n={gn}) "
            f"= {(gm)/gse if gse>0 else float('nan'):.1f} SE   "
            f"[{'代价律成立' if cost_ok[d] else '不显著'}]")
    lines.append("")
    if anchor_ok is False:
        v = ("DELTA-SANITY-FAIL — delta=400 未复现已确立的阈值结构。"
             "这是与既有结果的矛盾,**先查 bug/环境,不要改论文**。")
    elif not ident_ok:
        v = "INCONCLUSIVE — 有效数据不足。"
    elif all(ident_ok.values()) and all(cost_ok.values()):
        v = (f"DELTA-SCOPE-BROAD — 可识别性阈值与代价律在 delta>={min(DELTAS):.0f} Ma 全区间成立;"
             "论文可主张适用于该范围内的现实漂移量级。")
    elif ident_ok.get(ANCHOR_DELTA) and not all(ident_ok.values()):
        bad = [f"{d:.0f}" for d in DELTAS if not ident_ok.get(d, False)]
        v = (f"DELTA-SCOPE-LIMITED — delta={','.join(bad)} Ma 处效应不显著;"
             "论文**必须写明漂移量级下界**,不得笼统声称适用于一切 unroofing。")
    else:
        v = "DELTA-MIXED — 可识别性与代价律的适用区间不一致,须逐条写清。"
    lines.append(f"VERDICT[delta]: {v}")
    return v


def verdict_floor(fcells, lines):
    """δ=0 灵活性地板。fcells[mt] = {"gain":[...]}
    预注册判据:λ=0 下时变模型是静态模型的无惩罚超集,若真实漂移为零时 werr_gain 仍显著为正,
    则块一的绝对水平含与漂移无关的分量,主结论 1 必须重述。"""
    lines += ["", "=" * 68, "AXIS FLOOR (a) — δ=0 灵活性地板(块一绝对水平是否可解释)", "=" * 68]
    allg = [v for mt in sorted(fcells) for v in fcells[mt]["gain"]]
    if len(allg) < 2:
        lines.append("  数据不足,跳过")
        return "INCONCLUSIVE"
    for mt in sorted(fcells):
        m, sd, se, n = _stat(fcells[mt]["gain"])
        lines.append(f"  mt={mt:.2f}: werr_gain={m:+.3f}+/-{se:.3f} (n={n}) "
                     f"= {m/se if se>0 else float('nan'):+.1f} SE")
    m, sd, se, n = _stat(allg)
    lines.append(f"  合并  : werr_gain={m:+.3f}+/-{se:.3f} (n={n}) "
                 f"= {m/se if se>0 else float('nan'):+.1f} SE")
    if abs(m) <= SIG_SE * se:
        v = ("FLOOR-CLEAN — δ=0 时 gain 与 0 不可区分 ⇒ 无与漂移无关的灵活性地板;"
             "块一的绝对水平(0.180/0.447/0.638)可直接解释为漂移代价,主结论 1 口径不变。")
    elif m > 0:
        v = (f"FLOOR-POSITIVE — δ=0 时 gain={m:+.3f} 显著为正 ⇒ **存在与漂移无关的模型灵活性地板**;"
             f"块一三个数必须扣除该地板后重述,且需复查块二的 B 轴平台与 n 轴非单调"
             f"是否为同一伪影的两个投影。**主结论 1 的绝对水平陈述需修改。**")
    else:
        v = (f"FLOOR-NEGATIVE — δ=0 时 gain={m:+.3f} 显著为负(静态模型反而更准) ⇒ "
             f"时变模型在无漂移时被自身自由度拖累;需查收敛/restart 是否不足。")
    lines.append(f"VERDICT[floor]: {v}")
    return v


def verdict_n(cells, lines):
    """cells[(mt,b,g)] = dict(ratio=[...], gain=[...])。遍历**实际出现的**配置,
    这样 axis=floor 补的 (40,75) 低 n 锚点会自动并入本表,无需改 NCONFIGS。"""
    lines += ["", "=" * 68, "AXIS N — 要多少样本 / 多少颗粒才检得出", "=" * 68]
    det = {}
    present = sorted({(b, g) for (_mt, b, g) in cells}, key=lambda x: (x[1], x[0]))
    for (b, g) in present:
        g_all = (cells.get((0.0, b, g), {}).get("gain", []) +
                 cells.get((0.15, b, g), {}).get("gain", []))
        r0 = cells.get((0.0, b, g), {}).get("ratio", [])
        r15 = cells.get((0.15, b, g), {}).get("ratio", [])
        if len(g_all) < 2:
            lines.append(f"  B={b:3d} n={g:3d}: 数据不足,跳过")
            continue
        gm, _, gse, gn = _stat(g_all)
        det[(b, g)] = (gm - COST_GAIN_MIN) > SIG_SE * gse
        extra = ""
        if len(r0) > 1 and len(r15) > 1:
            m0, _, se0, _ = _stat(r0)
            m15, _, se15, _ = _stat(r15)
            pl = float(np.sqrt(se0 ** 2 + se15 ** 2))
            extra = (f"   ratio gap={m0-m15:+.3f} ({(m0-m15)/pl if pl>0 else float('nan'):.1f} SE)")
        lines.append(f"  B={b:3d} n={g:3d}:  werr_gain={gm:+.3f}+/-{gse:.3f} (n={gn}) "
                     f"= {gm/gse if gse>0 else float('nan'):.1f} SE  "
                     f"[{'检得出' if det[(b,g)] else '检不出'}]{extra}")
    lines.append("")
    by_b = {b: det[(b, g)] for (b, g) in det if g == BASE_G}
    by_g = {g: det[(b, g)] for (b, g) in det if b == BASE_B}
    if not det:
        v = "INCONCLUSIVE — 有效数据不足。"
    elif all(det.values()):
        v = (f"N-ALL-DETECTED — 所有档(含最小 B={min(b for b, _ in det)}、"
             f"最小 n={min(g for _, g in det)}) 均检得出;下界低于本次网格。"
             "⚠ 措辞纪律:这是**有界 null**('未分辨出差异'),不是'证明无影响'。")
    elif not any(det.values()):
        v = ("N-NONE-DETECTED — 全部检不出,与基准 B=40/n=300 的已确立结果矛盾,"
             "**先查 bug**。")
    else:
        yes = [f"B={b},n={g}" for (b, g), ok in det.items() if ok]
        no = [f"B={b},n={g}" for (b, g), ok in det.items() if not ok]
        v = (f"N-THRESHOLD-FOUND — 检得出:{'; '.join(yes)} | 检不出:{'; '.join(no)}。"
             "→ 论文可给出可操作的样本量建议(这正是地质学家会引用的那句话)。")
    lines.append(f"VERDICT[N]: {v}")
    if by_b:
        lines.append(f"  样本数轴(n=300 固定): " +
                     "  ".join(f"B={b}->{'检出' if ok else '未检出'}" for b, ok in sorted(by_b.items())))
    if by_g:
        lines.append(f"  颗粒数轴(B=40 固定): " +
                     "  ".join(f"n={g}->{'检出' if ok else '未检出'}" for g, ok in sorted(by_g.items())))
    return v


def crosscheck(dcells, anchor_dir, lines):
    """delta=400/基准N 档应与 out_anchor 的 C_lam0_r6 / D_mt15_r6 同种子同配置 → 免费复现检验。"""
    ref = {"C_lam0_r6": [], "D_mt15_r6": []}
    for z in load_dir(anchor_dir, {"cond", "ratio"}):
        c = str(z["cond"])
        if c in ref:
            ref[c].append(float(z["ratio"]))
    if not any(ref.values()):
        lines += ["", "[crosscheck] out_anchor/ 无可比数据,跳过(不阻塞)。"]
        return
    lines += ["", "-" * 68, "[crosscheck] delta=400 重跑 vs out_anchor 既有结果(同种子族、同配置)"]
    for mt, key in ((0.0, "C_lam0_r6"), (0.15, "D_mt15_r6")):
        new = dcells.get((mt, ANCHOR_DELTA), {}).get("ratio", [])
        old = ref[key]
        if len(new) > 1 and len(old) > 1:
            nm, _, nse, nn = _stat(new)
            om, _, ose, on = _stat(old)
            d = nm - om
            pl = float(np.sqrt(nse ** 2 + ose ** 2))
            flag = "一致" if abs(d) <= 2 * pl else "*** 不一致,先查环境/版本 ***"
            lines.append(f"  mt={mt:.2f}: 新 {nm:.3f}+/-{nse:.3f}(n={nn})  "
                         f"旧 {om:.3f}+/-{ose:.3f}(n={on})  diff={d:+.3f} ({flag})")


def figure(dcells, ncells, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    ax = axes[0]
    for mt, col in ((0.0, "C0"), (0.15, "C3")):
        ds = [d for d in DELTAS if (mt, d) in dcells and len(dcells[(mt, d)]["ratio"]) > 1]
        if not ds:
            continue
        mu = [_stat(dcells[(mt, d)]["ratio"])[0] for d in ds]
        se = [_stat(dcells[(mt, d)]["ratio"])[2] for d in ds]
        ax.errorbar(ds, mu, yerr=[3 * s for s in se], fmt="o-", color=col, capsize=4,
                    lw=2, label=f"mt={mt:.2f}")
        for d in ds:
            ax.scatter([d] * len(dcells[(mt, d)]["ratio"]), dcells[(mt, d)]["ratio"],
                       s=11, alpha=0.35, color=col)
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("true drift  delta (Ma)")
    ax.set_ylabel("drift recovery ratio")
    ax.set_title("identifiability vs drift magnitude (mean +/- 3SE)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ds = [d for d in DELTAS if (0.0, d) in dcells]
    if ds:
        gm, gse = [], []
        for d in ds:
            allg = dcells[(0.0, d)]["gain"] + dcells.get((0.15, d), {}).get("gain", [])
            m, _, s, _ = _stat(allg)
            gm.append(m); gse.append(s)
        ax.errorbar(ds, gm, yerr=[3 * s for s in gse], fmt="s-", color="C2", capsize=4, lw=2)
    ax.axhline(0.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("true drift  delta (Ma)")
    ax.set_ylabel("werr_gain  (cost of assuming static sources)")
    ax.set_title("cost law vs drift magnitude")

    ax = axes[2]
    keys = sorted({(b, g) for (_mt, b, g) in ncells}, key=lambda x: (x[1], x[0]))
    if keys:
        lbl = [f"B={b}\nn={g}" for b, g in keys]
        gm, gse = [], []
        for (b, g) in keys:
            allg = (ncells[(0.0, b, g)]["gain"] + ncells.get((0.15, b, g), {}).get("gain", []))
            m, _, s, _ = _stat(allg)
            gm.append(m); gse.append(s)
        ax.bar(range(len(gm)), gm, yerr=[3 * s for s in gse], capsize=4, color="C4")
        ax.set_xticks(range(len(gm))); ax.set_xticklabels(lbl, fontsize=8)
    ax.axhline(0.0, color="k", ls=":", lw=0.8)
    ax.set_ylabel("werr_gain")
    ax.set_title("detectability vs sampling effort (delta=400)")

    fig.tight_layout()
    fp = os.path.join(out_dir, "fig_battery2.png")
    fig.savefig(fp, dpi=150)
    return fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="delta", choices=["delta", "n", "floor", "all"])
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--out", default="out_battery2")
    ap.add_argument("--anchor-dir", default="out_anchor")
    ap.add_argument("--preset", default="full", choices=["full", "tiny"],
                    help="tiny = 本地 CPU 冒烟(步数/重启/种子全部砍小,结论无科学意义)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    global R, NA, NH, BASE_B, BASE_G, DELTAS, NCONFIGS, FLOOR_NGRAIN
    steps, restarts = STEPS, RESTARTS
    if args.preset == "tiny":
        FLOOR_NGRAIN = 60
        # 冒烟档只验管线连通与出图,科学上无意义。三条成本轴**必须一起砍**:
        # Sinkhorn ~ G^2=(NA*NH)^2、~steps、~B_train(实测 CPU 32x8/steps60:B=20 27s、B=40 51s)。
        # 只砍 steps 不砍网格与 B 会让"冒烟"跑成 20+ 分钟。
        R, steps, restarts = 2, 25, 1
        NA, NH = 24, 6
        BASE_B, BASE_G = 12, 200
        DELTAS = [200.0, 400.0]
        NCONFIGS = [(8, 200), (12, 120)]

    os.makedirs(args.out, exist_ok=True)
    tasks = build(args.axis)
    nfit = len(tasks) * restarts * 2          # FULL + DRIFT0
    t0 = time.time()
    print(f"[battery2] axis={args.axis} preset={args.preset} world={args.world} "
          f"tasks={len(tasks)} fits={nfit} R={R} lam={LAM} restarts={restarts} "
          f"steps={steps} cuda={torch.cuda.is_available()}", flush=True)
    print(f"[battery2] 预注册判据已写死于源码 verdict_*(),跑后不得修改。", flush=True)

    if args.world > 1 and torch.cuda.is_available():
        import torch.multiprocessing as mp
        mp.spawn(worker, args=(args.world, tasks, args.out, steps, restarts),
                 nprocs=args.world, join=True)
    else:
        worker(0, 1, tasks, args.out, steps, restarts)

    dcells, ncells, fcells = {}, {}, {}
    for z in load_dir(args.out, {"kind", "mt", "delta", "ratio", "werr_gain"}):
        k = str(z["kind"])
        mt, d = float(z["mt"]), float(z["delta"])
        b, g = int(z["b"]), int(z["g"])
        if k == "delta":
            rec = dcells.setdefault((mt, d), {"ratio": [], "gain": []})
        elif k == "floor0":
            rec = fcells.setdefault(mt, {"ratio": [], "gain": []})
        else:            # "n" 与 "lown" 同表——lown 就是 (BASE_B, FLOOR_NGRAIN) 这一格
            rec = ncells.setdefault((mt, b, g), {"ratio": [], "gain": []})
        rec["ratio"].append(float(z["ratio"]))   # δ=0 档为 NaN,floor 判据只用 gain
        rec["gain"].append(float(z["werr_gain"]))

    lines = [f"H 线 Battery 2 承重轴体检报告   axis={args.axis} preset={args.preset}",
             f"配置: lam={LAM} restarts={restarts} steps={steps} R={R} "
             f"t_ov={T_OV} grid={NA}x{NH}   wall={time.time()-t0:.0f}s"]
    if fcells:                       # 地基先判:它决定块一的绝对水平能否被解释
        verdict_floor(fcells, lines)
    if dcells:
        verdict_delta(dcells, lines)
        crosscheck(dcells, args.anchor_dir, lines)
    if ncells:
        verdict_n(ncells, lines)
    if args.preset == "tiny":
        lines += ["", "*** preset=tiny:仅验证管线连通,结论无科学意义(步数未收敛)。***"]

    report = "\n".join(lines)
    print("\n" + report, flush=True)
    with open(os.path.join(args.out, "battery2_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    fp = figure(dcells, ncells, args.out)
    np.savez(os.path.join(args.out, "battery2_result.npz"),
             deltas=np.array(DELTAS), nconfigs=np.array(NCONFIGS),
             **{f"d_{int(d)}_{mt:.2f}_{q}": np.array(v[q])
                for (mt, d), v in dcells.items() for q in ("ratio", "gain")},
             **{f"n_{b}_{g}_{mt:.2f}_{q}": np.array(v[q])
                for (mt, b, g), v in ncells.items() for q in ("ratio", "gain")})
    print(f"\n[done] {args.out}/  fig={fp}  wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
