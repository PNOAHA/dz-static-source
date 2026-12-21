"""drift_bias_diag.py — 判定 canary 的"漂移恢复率≈0.5"是物理简并还是代码 artifact。

canary(49格,4卡2h46m)观察:δ̂/δ_true 全体均值 0.515,随 δ 单调恶化(0.64→0.45),与 ρ 无关。
三个竞争解释,本脚本一次全测:
  ① 正则 artifact:LAM_DRIFT·‖δ_norm‖² 平方罚对大 δ 相对更重(δ=400 占 S ~7% vs δ=67 仅 0.2%)
     → 单独就能解释"欠估随 δ 加剧"。测法:扫 λ ∈ {0 … 2e-3}。
  ② 未收敛 artifact:500 steps 不够、δ 还在爬。测法:steps 500 vs 1500。
  ③ 物理简并:drift 与 mixing 趋势不可分。测法:mixing 趋势幅度 0(常数权重) vs 0.15(canary 设定)。

判据(以最佳配置 λ=0 & steps=1500 的平均恢复率为准):
  >0.85 ARTIFACT  → canary 欠估结论作废,改配置重跑 canary
  0.65-0.85 PARTIAL → 部分 artifact,须用最佳配置重跑
  <0.65 PHYSICAL  → 简并是真的,可据此设计全量 Battery 2
外加:若 mix_trend=0 的恢复率显著高于 0.15,则"简并根源=mixing 趋势"坐实(Battery0 S1 vs S2 已暗示)。

跑法(单卡,~20-30 min):  cd /private/battery1 && python -u drift_bias_diag.py > diag.log 2>&1 &
自包含(自带生成器),只依赖同目录 phase_canary.py + tvw_common.py。
"""
import sys
import time

import numpy as np
import torch

import phase_canary as pc
from tvw_common import cost_matrix, eps_schedule, make_grid

CELLS = [(0.30, 400.0), (0.70, 400.0)]      # 大 δ 最能暴露正则效应;两档源重叠
LAMS = [0.0, 1e-5, 1e-4, 5e-4, 2e-3]        # 5e-4 = canary 用的值
RESTARTS = 2
CANARY_LAM, CANARY_STEPS, CANARY_MT = 5e-4, 500, 0.15


def gen(t_ov, drift_ma, grid, cfg, seed, mix_trend):
    """与 phase_canary.gen_cell 同,但 mixing 趋势幅度可调(0=常数权重对照)。"""
    rng = np.random.default_rng(seed)
    A_center = pc.A_FAR + (pc.A_NEAR - pc.A_FAR) * t_ov
    driftA = np.array([-drift_ma, 0.0])
    B = cfg["B_train"] + cfg["B_test"]
    s_t = rng.uniform(0, 1, B)
    w_A = np.clip(0.45 + mix_trend * s_t + rng.normal(0, 0.02, B), 0.05, 0.95)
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
    return {
        "beta": torch.tensor(beta[:cfg["B_train"]], dtype=t),
        "beta_test": torch.tensor(beta[cfg["B_train"]:], dtype=t),
        "s_t": torch.tensor(s_t[:cfg["B_train"]], dtype=t),
        "s_t_test": torch.tensor(s_t[cfg["B_train"]:], dtype=t),
        "D_base": torch.tensor(D, dtype=t), "rho": 0.0, "drift_true": drift_ma,
        "w_true": torch.tensor(w_A[:cfg["B_train"]], dtype=t),
    }


def run(t_ov, drift_ma, lam, steps, mix_trend, grid, C, sched, device, seed=777):
    pc.LAM_DRIFT = lam                                    # _fit 读模块级常量
    cfg = dict(pc.PRESETS["canary"])
    cfg["steps"], cfg["restarts"] = steps, RESTARTS
    data = gen(t_ov, drift_ma, grid, cfg, seed, mix_trend)
    D = data["D_base"].to(device)
    best = min((pc._fit(data, grid, C, sched, True, seed + 100 * r, cfg, device)
                for r in range(RESTARTS)), key=lambda f: f["S"])
    _, a = pc._arc_weight(best, D, device)
    de = float(best["model"].delta_phys().detach().cpu()[a, 0].item())
    return de, de / (-drift_ma)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = pc.PRESETS["canary"]
    grid = make_grid(cfg["na"], cfg["nh"], device)
    C = cost_matrix(grid)
    sched = eps_schedule(blur=pc.BLUR, factor=0.75, n_last=30)
    t0 = time.time()
    print(f"[diag] device={device} grid={cfg['na']}x{cfg['nh']} restarts={RESTARTS} "
          f"cells={CELLS}", flush=True)
    print(f"[diag] canary 基线 λ={CANARY_LAM:.0e} steps={CANARY_STEPS} mt={CANARY_MT} "
          f"→ 恢复率 ~0.5\n", flush=True)

    def block(title, combos):
        print(f"=== {title} ===", flush=True)
        out = {}
        for key, lam, steps, mt in combos:
            rs = []
            for t_ov, dm in CELLS:
                de, ratio = run(t_ov, dm, lam, steps, mt, grid, C, sched, device)
                rs.append(ratio)
                print(f"  {key:22s} t_ov={t_ov:.2f} δ={dm:.0f} → δ̂={de:+8.1f} "
                      f"ratio={ratio:.3f}  ({time.time()-t0:.0f}s)", flush=True)
            out[key] = float(np.mean(rs))
            print(f"  {key:22s} MEAN ratio = {out[key]:.3f}\n", flush=True)
        return out

    r_lam = block("① 正则扫描 (steps=500, mt=0.15)",
                  [(f"λ={l:.0e}", l, 500, CANARY_MT) for l in LAMS])
    r_step = block("② 收敛检验 (steps=1500)",
                   [("λ=0 steps=1500", 0.0, 1500, CANARY_MT),
                    ("λ=5e-4 steps=1500", CANARY_LAM, 1500, CANARY_MT)])
    r_mix = block("③ mixing 对照 (λ=0, steps=1500)",
                  [("mt=0.00 常数权重", 0.0, 1500, 0.0),
                   ("mt=0.15 canary设定", 0.0, 1500, 0.15)])

    best = r_step.get("λ=0 steps=1500", 0.0)
    print("=== 汇总 ===", flush=True)
    print(f"  canary 基线(λ=5e-4,steps=500)      ≈ 0.515 (49格实测)", flush=True)
    print(f"  λ=0, steps=500                     = {r_lam.get('λ=0e+00', float('nan')):.3f}", flush=True)
    print(f"  λ=0, steps=1500 (最佳配置)          = {best:.3f}", flush=True)
    print(f"  常数 mixing(mt=0) vs 有趋势(mt=0.15) = "
          f"{r_mix.get('mt=0.00 常数权重', float('nan')):.3f} vs "
          f"{r_mix.get('mt=0.15 canary设定', float('nan')):.3f}", flush=True)
    if best > 0.85:
        v = "ARTIFACT — 欠估主要来自正则/未收敛;canary 的'欠估一半'作废,改 λ/steps 重跑 canary"
    elif best > 0.65:
        v = "PARTIAL — 正则/收敛贡献了一部分;须用最佳配置重跑 canary 再下结论"
    else:
        v = "PHYSICAL — 与正则/步数无关,'漂移幅度与 mixing 简并'成立,可据此设计全量"
    print(f"\nVERDICT: {v}", flush=True)
    mt0 = r_mix.get("mt=0.00 常数权重", float("nan"))
    mt1 = r_mix.get("mt=0.15 canary设定", float("nan"))
    if np.isfinite(mt0) and np.isfinite(mt1) and mt0 - mt1 > 0.2:
        print("ROOT-CAUSE: 常数 mixing 下恢复率显著更高 → **简并根源 = mixing 趋势**(可写进论文)",
              flush=True)
    print(f"[done] wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
