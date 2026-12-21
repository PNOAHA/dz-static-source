"""analyze_b2.py — Battery 2 的零算力重算(不跑任何 fit,只读 out_battery2/*.npz)。

【为什么单独写】先例审查(2026-08-01)判定:真正防住 fatal 攻击的不是补实验,而是把已有结果
重算成审稿人认的形式。本脚本产出 6 项,全部来自已存盘的 npz,**零 GPU**。

【⚠ 一项做不到,必须诚实报告】审查建议的"配对差值 SE"(共同随机数方差缩减)在本数据上**不可用**:
battery2.seed_of() 把 b_train / n_grains / delta 掺进了种子,故不同配置用的是**完全独立的随机实现**,
没有共同随机数就没有协方差可扣。本脚本会实测各配置的种子集重叠度并报告,不假装能配对。
→ 教训:跨配置比较的仿真,种子应只跟 rep 走,配置差异靠参数而非换种子。

跑法(容器或本地皆可,只需 numpy+matplotlib):
    python analyze_b2.py --out out_battery2
产出 out_battery2/analysis_report.txt + fig_b2_analysis.png
"""
import argparse
import math
import os
import sys

import numpy as np

BASE_B, BASE_G, ANCHOR_DELTA = 40, 300, 400.0
TOST_MARGIN = 0.10          # 预先声明的等价边界(审查建议 0.10),跑前定,不得事后调


def load(out):
    recs = []
    broken = []
    for fn in sorted(os.listdir(out)):
        if not fn.endswith(".npz") or not fn.startswith("b2_"):
            continue
        try:
            z = np.load(os.path.join(out, fn))
            recs.append({k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files})
        except Exception as e:
            broken.append((fn, type(e).__name__))
    return recs, broken


def stat(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    n = len(v)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    sd = v.std(ddof=1) if n > 1 else math.nan
    return float(v.mean()), float(sd), float(sd / math.sqrt(n)) if n > 1 else math.nan, n


def group(recs, keyfn, field):
    d = {}
    for r in recs:
        d.setdefault(keyfn(r), []).append(float(r[field]))
    return d


def diff_se(a, b):
    """独立两组均值差的 SE(无配对)。"""
    _, _, sa, na = stat(a)
    _, _, sb, nb = stat(b)
    if not (np.isfinite(sa) and np.isfinite(sb)):
        return math.nan
    return float(math.sqrt(sa ** 2 + sb ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_battery2")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    recs, broken = load(args.out)
    L = ["Battery 2 零算力重算报告  (不跑 fit,只读已存 npz)",
         f"读入 {len(recs)} 条记录" + (f"  ⚠ 损坏 {len(broken)} 个: {broken[:5]}" if broken else "")]

    d_recs = [r for r in recs if str(r["kind"]) == "delta"]
    f_recs = [r for r in recs if str(r["kind"]) == "floor0"]
    # ⚠ 基准格 (B=40,n=300,δ=400) 的数据存在 delta 块里(kind="delta"),不在 kind="n" 里。
    # 必须在**取数这一层**并进来,否则每个消费点都要各补一次 fallback——补一处漏两处
    # (2026-08-01 实测:第 2 节补了、第 5 节与图没补,画出的 B 轴直接缺了最关键的 40)。
    _base = [r for r in d_recs if abs(float(r["delta"]) - ANCHOR_DELTA) < 1e-6
             and int(r["b"]) == BASE_B and int(r["g"]) == BASE_G]
    n_recs = [r for r in recs if str(r["kind"]) in ("n", "lown")] + _base
    L.append(f"  基准格 (B={BASE_B},n={BASE_G},δ={ANCHOR_DELTA:.0f}) 从 delta 块并入 N 表: {len(_base)} 条")

    # ---------- 0. 配对可行性实测(诚实项) ----------
    L += ["", "=" * 70, "0. 配对分析可行性(审查建议的方差缩减能否用)", "=" * 70]
    seeds_by_cfg = {}
    for r in n_recs:
        seeds_by_cfg.setdefault((int(r["b"]), int(r["g"])), set()).add(int(r["seed"]))
    cfgs = sorted(seeds_by_cfg)
    if len(cfgs) >= 2:
        a, b = cfgs[0], cfgs[1]
        inter = len(seeds_by_cfg[a] & seeds_by_cfg[b])
        L.append(f"  配置 {a} 与 {b} 的种子交集 = {inter} / {len(seeds_by_cfg[a])}")
        if inter == 0:
            L += ["  ⇒ **配对不可用**:各配置随机实现完全独立(种子含 b/g),无共同随机数可扣协方差。",
                  "     所有跨配置比较一律按独立两样本报 SE。这是设计缺陷,不是本脚本的局限。",
                  "     教训:跨配置比较的仿真,种子应只跟 rep 走。"]
        else:
            L.append("  ⇒ 存在共同种子,可做配对分析(本脚本未实现,需按 seed 对齐后算差值方差)。")

    # ---------- 1. ratio gap 的 SE(块二只报了 gain 的 SE) ----------
    L += ["", "=" * 70, "1. ratio gap 的 SE(原报告中三个 gap 数裸奔,补上)", "=" * 70,
          "   配置            gap      SE     |t|      werr_gain    SE     |t|"]
    gap_by_cfg = {}
    for (b, g) in sorted({(int(r["b"]), int(r["g"])) for r in n_recs}, key=lambda x: (x[1], x[0])):
        sel = [r for r in n_recs if int(r["b"]) == b and int(r["g"]) == g]
        r0 = [float(r["ratio"]) for r in sel if abs(float(r["mt"])) < 1e-9]
        r15 = [float(r["ratio"]) for r in sel if abs(float(r["mt"]) - 0.15) < 1e-9]
        gn = [float(r["werr_gain"]) for r in sel]
        m0, _, se0, _ = stat(r0)
        m15, _, se15, _ = stat(r15)
        gap = m0 - m15
        gse = diff_se(r0, r15)
        gm, _, gsem, _ = stat(gn)
        gap_by_cfg[(b, g)] = (gap, gse)
        L.append(f"   B={b:3d} n={g:3d}   {gap:+.3f}  {gse:.3f}  {abs(gap/gse) if gse else float('nan'):5.1f}"
                 f"      {gm:+.3f}   {gsem:.3f}  {abs(gm/gsem) if gsem else float('nan'):5.1f}")

    # ---------- 2. 双速率检验(本轮最值钱的一句,完全免费) ----------
    L += ["", "=" * 70, "2. 双速率检验:'知道有问题' vs '量化它' 饱和速度不同", "=" * 70]
    g40 = [float(r["werr_gain"]) for r in n_recs
           if int(r["b"]) == BASE_B and int(r["g"]) == BASE_G] or \
          [float(r["werr_gain"]) for r in d_recs
           if abs(float(r["delta"]) - ANCHOR_DELTA) < 1e-6]
    g80 = [float(r["werr_gain"]) for r in n_recs if int(r["b"]) == 80 and int(r["g"]) == BASE_G]
    if g40 and g80:
        m40, _, s40, n40 = stat(g40)
        m80, _, s80, n80 = stat(g80)
        dg, dgse = m80 - m40, diff_se(g80, g40)
        L.append(f"   werr_gain : B=40 {m40:+.3f}+/-{s40:.3f} → B=80 {m80:+.3f}+/-{s80:.3f}  "
                 f"Δ={dg:+.3f}+/-{dgse:.3f} ({abs(dg/dgse) if dgse else float('nan'):.1f} SE)")
    k40, k80 = gap_by_cfg.get((BASE_B, BASE_G)), gap_by_cfg.get((80, BASE_G))
    if k40 is None:            # 基准格在 delta 块里
        r0 = [float(r["ratio"]) for r in d_recs
              if abs(float(r["delta"]) - ANCHOR_DELTA) < 1e-6 and abs(float(r["mt"])) < 1e-9]
        r15 = [float(r["ratio"]) for r in d_recs
               if abs(float(r["delta"]) - ANCHOR_DELTA) < 1e-6 and abs(float(r["mt"]) - 0.15) < 1e-9]
        if r0 and r15:
            k40 = (stat(r0)[0] - stat(r15)[0], diff_se(r0, r15))
    if k40 and k80:
        dk = k80[0] - k40[0]
        dkse = float(math.sqrt(k40[1] ** 2 + k80[1] ** 2))
        L.append(f"   ratio gap : B=40 {k40[0]:+.3f}+/-{k40[1]:.3f} → B=80 {k80[0]:+.3f}+/-{k80[1]:.3f}  "
                 f"Δ={dk:+.3f}+/-{dkse:.3f} ({abs(dk/dkse) if dkse else float('nan'):.1f} SE)")
        L += ["", "   判读:若 werr_gain 的 Δ 已落在噪声内而 ratio gap 的 Δ 仍为正,则可写",
              "   '约 B≈40 足以**知道**存在问题,但不足以**量化**它'——采样侧的可识别性平台。",
              "   ⚠ 两个 Δ 都要报 SE;任一不显著都只能写成'趋势'不能写成'不同速率'。"]

    # ---------- 3. 等成本对比(唯一直接检验'多采样本优于多测颗粒'的分析) ----------
    # ---------- 2b. 颗粒数轴上的双指标分离(2026-08-02 实测发现:拐点在 ratio gap 不在 werr_gain) ----------
    L += ["", "=" * 70, "2b. 颗粒数轴双指标分离:检测饱和 vs 量化崩溃", "=" * 70,
          "   ⚠ 教训:我与先例审查当初都只盯 werr_gain 找拐点(它是平的),拐点其实在 ratio gap 上。",
          "     多指标实验里'某指标无拐点'≠'无拐点'。"]
    rows = []
    for g in sorted({int(r["g"]) for r in n_recs if int(r["b"]) == BASE_B}):
        sel = [r for r in n_recs if (int(r["b"]), int(r["g"])) == (BASE_B, g)]
        gm, _, gse, _ = stat([float(r["werr_gain"]) for r in sel])
        r0 = [float(r["ratio"]) for r in sel if abs(float(r["mt"])) < 1e-9]
        r15 = [float(r["ratio"]) for r in sel if abs(float(r["mt"]) - 0.15) < 1e-9]
        if not (r0 and r15):
            continue
        gap = stat(r0)[0] - stat(r15)[0]
        gpse = diff_se(r0, r15)
        rows.append((g, gm, gse, gap, gpse))
        L.append(f"   n={g:3d}:  检测 werr_gain={gm:+.3f}+/-{gse:.3f} "
                 f"({abs(gm/gse) if gse else float('nan'):4.1f} SE)   "
                 f"量化 ratio_gap={gap:+.3f}+/-{gpse:.3f} "
                 f"({abs(gap/gpse) if gpse else float('nan'):4.1f} SE)")
    for i in range(len(rows) - 1):
        g1, _, _, k1, s1 = rows[i]
        g2, _, _, k2, s2 = rows[i + 1]
        d = k2 - k1
        ds = math.sqrt(s1 ** 2 + s2 ** 2)
        t = abs(d / ds) if ds else float("nan")
        L.append(f"   量化跃升 n={g1}→{g2}: Δ(ratio_gap)={d:+.3f}+/-{ds:.3f} ({t:.1f} SE)"
                 + ("   ← **拐点**" if (t > 3 and d > 0) else ""))
    L += ["   ⇒ 若检测在全 n 区间平坦而量化在某个 n 之下崩溃,可写:",
          "     '检测源漂移造成的损害在很低颗粒数即饱和,量化漂移幅度则需要显著更多颗粒'。",
          "   🔴 措辞红线:必须钉死 observable——本文测的是**检出权重损害**的功效,",
          "     **不是**年龄谱代表性/MDA/次要组分检出。否则'n=75 够用'会被拿去给低质量数据背书。"]

    L += ["", "=" * 70, "3. 等成本对比(总分析数相同,样本多 vs 颗粒多)", "=" * 70]
    pairs = [((BASE_B, 150), (20, BASE_G), "6,000 analyses"),
             ((80, BASE_G), (BASE_B, 600), "24,000 analyses")]
    combo = []
    for rich, poor, label in pairs:
        a = [float(r["werr_gain"]) for r in n_recs if (int(r["b"]), int(r["g"])) == rich]
        b_ = [float(r["werr_gain"]) for r in n_recs if (int(r["b"]), int(r["g"])) == poor]
        if not (a and b_):
            L.append(f"   {label}: 数据不全,跳过")
            continue
        ma, _, sa, _ = stat(a)
        mb, _, sb, _ = stat(b_)
        d, dse = ma - mb, diff_se(a, b_)
        combo.append((d, dse))
        L.append(f"   {label:16s} B={rich[0]}xn={rich[1]} ({ma:+.3f}) − B={poor[0]}xn={poor[1]} ({mb:+.3f})"
                 f" = {d:+.3f}+/-{dse:.3f}  ({abs(d/dse) if dse else float('nan'):.1f} SE)")
    if len(combo) == 2:
        w = [1 / (s ** 2) for _, s in combo]
        cm = sum(wi * d for wi, (d, _) in zip(w, combo)) / sum(w)
        cse = math.sqrt(1 / sum(w))
        z = cm / cse
        # 双侧正态 p
        p = math.erfc(abs(z) / math.sqrt(2))
        L += [f"   逆方差合并: {cm:+.3f}+/-{cse:.3f}  z={z:+.2f}  p≈{p:.2f}",
              "   ⚠ 若 p>0.05:只能写成 'consistent but statistically unresolved tendency',",
              "     **不得**作为采样建议或祈使口号。"]

    # ---------- 4. TOST 等价检验(把'未检出'变成'有界 null') ----------
    L += ["", "=" * 70, f"4. TOST 等价检验(预注册边界 ±{TOST_MARGIN:.2f}) — 颗粒数轴", "=" * 70]
    gs = sorted({int(r["g"]) for r in n_recs if int(r["b"]) == BASE_B})
    ref = [float(r["werr_gain"]) for r in n_recs if (int(r["b"]), int(r["g"])) == (BASE_B, BASE_G)] or g40
    for g in gs:
        if g == BASE_G:
            continue
        a = [float(r["werr_gain"]) for r in n_recs if (int(r["b"]), int(r["g"])) == (BASE_B, g)]
        if not (a and ref):
            continue
        ma, _, _, _ = stat(a)
        mr, _, _, _ = stat(ref)
        d, dse = ma - mr, diff_se(a, ref)
        lo, hi = d - 1.645 * dse, d + 1.645 * dse      # 90% CI = TOST 双单侧
        eq = (lo > -TOST_MARGIN) and (hi < TOST_MARGIN)
        L.append(f"   n={g:3d} vs n={BASE_G}: Δ={d:+.3f}  90%CI [{lo:+.3f},{hi:+.3f}]  "
                 f"{'等价(可写 bounded null)' if eq else '**不等价** — 区间超出 ±' + f'{TOST_MARGIN}'}")
    L.append("   ⇒ 未通过等价检验时,禁止写 'no effect';只能写 'we resolve no effect larger than X'。")

    # ---------- 5. 绝对曲线(gain 是比值,绝对水平才看得出天花板) ----------
    L += ["", "=" * 70, "5. 绝对误差水平(gain 已平但 werr_tv 是否仍在降?)", "=" * 70,
          "   ⚠ 用**中位数**:werr 分布右偏,单个 fit 的大 werr_static 会把均值整个拖走",
          "     (合成数据实测:一个离群值把该列均值顶到 8322,图的 y 轴被拉到 15000)。",
          "   配置            werr_tv(FULL)      werr_static(D0)     gain(中位)"]
    abs_by_b = {}
    for (b, g) in sorted({(int(r["b"]), int(r["g"])) for r in n_recs}, key=lambda x: (x[1], x[0])):
        sel = [r for r in n_recs if (int(r["b"]), int(r["g"])) == (b, g)]
        vf = np.array([float(r["werr_full"]) for r in sel])
        vd = np.array([float(r["werr_d0"]) for r in sel])
        vg = np.array([float(r["werr_gain"]) for r in sel])
        vf, vd, vg = vf[np.isfinite(vf)], vd[np.isfinite(vd)], vg[np.isfinite(vg)]
        # 中位数的 SE 必须用**稳健尺度**:若仍用样本 sd,离群值会把 SE 顶到 7000+
        # (2026-08-01 实测踩过)。改用 MAD:sigma_hat = 1.4826*MAD,SE_med = 1.253*sigma_hat/sqrt(n)。
        def _med_se(v):
            m = float(np.median(v))
            mad = float(np.median(np.abs(v - m)))
            return m, 1.253 * 1.4826 * mad / math.sqrt(len(v))
        mf, sf = _med_se(vf)
        md, sd_ = _med_se(vd)
        mg = float(np.median(vg))
        n_out = int((vd > np.median(vd) + 5 * (np.percentile(vd, 75) - np.percentile(vd, 25))).sum())
        if g == BASE_G:
            abs_by_b[b] = (mf, sf, md, sd_)
        flag = f"  ⚠{n_out} 个离群" if n_out else ""
        L.append(f"   B={b:3d} n={g:3d}    {mf:.4f}+/-{sf:.4f}   {md:.4f}+/-{sd_:.4f}   {mg:+.3f}{flag}")
    L.append("   ⇒ 若 gain 已平而 werr_tv 仍随 B 下降,诚实头条 = '40 个样本足以知道有问题,不足以解决它'。")

    # ---------- 6. floor(若已跑) ----------
    if f_recs:
        L += ["", "=" * 70, "6. δ=0 灵活性地板", "=" * 70]
        m, _, se, n = stat([float(r["werr_gain"]) for r in f_recs])
        L.append(f"   合并 werr_gain = {m:+.3f}+/-{se:.3f} (n={n}) = {m/se if se else float('nan'):+.1f} SE")
        L.append("   ⇒ 与 0 不可区分 ⇒ 块一绝对水平可解释;显著为正 ⇒ 主结论 1 需扣除地板后重述。")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bs = sorted(abs_by_b)
        if len(bs) >= 2:
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
            ax = axes[0]
            ax.errorbar(bs, [abs_by_b[b][0] for b in bs], yerr=[3 * abs_by_b[b][1] for b in bs],
                        fmt="o-", capsize=4, label="time-varying model (werr_tv)")
            ax.errorbar(bs, [abs_by_b[b][2] for b in bs], yerr=[3 * abs_by_b[b][3] for b in bs],
                        fmt="s--", capsize=4, label="static model (werr_static)")
            ax.set_xlabel("number of time-slice samples  B")
            ax.set_ylabel("weight error")
            ax.set_title("absolute error levels (n=300, delta=400)")
            ax.legend(fontsize=8)
            ax = axes[1]
            gg = [k for k in sorted(gap_by_cfg) if k[1] == BASE_G]
            if gg:
                xs = [k[0] for k in gg]
                ax.errorbar(xs, [gap_by_cfg[k][0] for k in gg],
                            yerr=[3 * gap_by_cfg[k][1] for k in gg], fmt="^-", capsize=4,
                            color="C3", label="ratio gap (quantify)")
            gv = [(b, stat([float(r["werr_gain"]) for r in n_recs
                            if (int(r["b"]), int(r["g"])) == (b, BASE_G)]))
                  for b in bs]
            ax.errorbar([b for b, _ in gv], [s[0] for _, s in gv],
                        yerr=[3 * s[2] for _, s in gv], fmt="o-", capsize=4,
                        color="C2", label="werr_gain (detect)")
            ax.set_xlabel("number of time-slice samples  B")
            ax.set_ylabel("effect size")
            ax.set_title("two saturation rates: detect vs quantify")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fp = os.path.join(args.out, "fig_b2_analysis.png")
            fig.savefig(fp, dpi=150)
            L.append(f"\n[fig] {fp}")
    except Exception as e:
        L.append(f"\n[fig] 绘图跳过: {type(e).__name__}: {e}")

    rep = "\n".join(L)
    print(rep)
    with open(os.path.join(args.out, "analysis_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(rep + "\n")


if __name__ == "__main__":
    main()
