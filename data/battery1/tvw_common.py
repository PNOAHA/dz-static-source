"""tvw_common.py — H 线 Battery 0 核心数值:网格、log-domain Sinkhorn(debiased, envelope 梯度)、
atom 平移 pushforward、监督 KL-NMF 经典基线。

约束:torch>=2.4 + numpy + scipy only(容器离线,零新依赖);全程 FP32,无 FP64 依赖。
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

# ---------------- 物理域 ----------------
AGE_MIN, AGE_MAX = 0.0, 3000.0     # Ma
HF_MIN, HF_MAX = -30.0, 15.0       # epsilon-Hf
# 漂移参数统一存归一化单位(grid_sample 约定:全轴跨度=2);物理值 = delta * HALF_RANGE
HALF_RANGE = torch.tensor([(AGE_MAX - AGE_MIN) / 2.0, (HF_MAX - HF_MIN) / 2.0])


def make_grid(na, nh, device):
    """共同网格。返回 dict:edges/centers(物理单位)、X(G,2) 归一化坐标、形状。
    Flatten 约定:index = ih*na + ia(行=εHf,列=age),与 (nh,na) 图像 reshape 一致。"""
    age_edges = np.linspace(AGE_MIN, AGE_MAX, na + 1)
    hf_edges = np.linspace(HF_MIN, HF_MAX, nh + 1)
    age_c = 0.5 * (age_edges[:-1] + age_edges[1:])
    hf_c = 0.5 * (hf_edges[:-1] + hf_edges[1:])
    xa = (age_c - AGE_MIN) / (AGE_MAX - AGE_MIN)          # [0,1]
    xh = (hf_c - HF_MIN) / (HF_MAX - HF_MIN)              # [0,1]
    gx = np.tile(xa[None, :], (nh, 1))                    # (nh,na)
    gy = np.tile(xh[:, None], (1, na))
    X = np.stack([gx.ravel(), gy.ravel()], axis=1)        # (G,2)
    return {
        "na": na, "nh": nh, "G": na * nh,
        "age_edges": age_edges, "hf_edges": hf_edges,
        "age_c": age_c, "hf_c": hf_c,
        "X": torch.tensor(X, dtype=torch.float32, device=device),
    }


def cost_matrix(grid):
    X = grid["X"]
    return torch.cdist(X, X, p=2).pow_(2)                 # (G,G) 归一化坐标平方欧氏


def eps_schedule(blur=0.05, scale0=1.0, factor=0.7, n_last=10):
    """ε-scaling:尺度几何退火到 blur,ε=scale²;末端 n_last 次固定迭代。"""
    sched, s = [], scale0
    while s > blur:
        sched.append((s * s, 1))
        s *= factor
    sched.append((blur * blur, n_last))
    return sched


def _f_update(g, logb, C, eps):
    # f_i = -eps * LSE_j[ g_j/eps + logb_j - C_ij/eps ]
    return -eps * torch.logsumexp(
        (g / eps + logb).unsqueeze(1) - C.unsqueeze(0) / eps, dim=2)


def _marg_err(f, g, loga, logb, C, eps):
    # 行边际 = a*exp((f-f_next)/eps),与 a 的 L1 偏差
    f_next = _f_update(g, logb, C, eps)
    a = loga.exp()
    return (a * ((f - f_next) / eps).exp() - a).abs().sum(dim=1)


def sinkhorn_potentials(loga, logb, C, sched, tol=None, extra_max=0):
    """OT_eps(a,b) 的对偶 potential (f,g),batched (B,G)。no_grad 场景调用。
    tol/extra_max:评估模式,在末端 eps 继续迭代直到边际误差<tol(每 10 次检查)。"""
    f = torch.zeros_like(loga)
    g = torch.zeros_like(logb)
    for eps, n_it in sched:
        for _ in range(n_it):
            f = _f_update(g, logb, C, eps)
            g = _f_update(f, loga, C.t(), eps)
    eps = sched[-1][0]
    if tol is not None:
        for it in range(extra_max):
            f = _f_update(g, logb, C, eps)
            g = _f_update(f, loga, C.t(), eps)
            if it % 10 == 9 and float(_marg_err(f, g, loga, logb, C, eps).max()) < tol:
                break
    return f, g, _marg_err(f, g, loga, logb, C, eps)


def sym_potentials(loga, C, sched):
    """OT_eps(a,a) 对称 potential,阻尼迭代 f <- (f+T(f))/2。"""
    f = torch.zeros_like(loga)
    for eps, n_it in sched:
        for _ in range(max(n_it, 2)):
            f = 0.5 * (f + _f_update(f, loga, C, eps))
    return f


def sinkhorn_divergence(alpha, beta, C, sched, g_bb_dot_b=None, tol=None, extra_max=0):
    """Debiased S_eps(alpha,beta)。返回 (surrogate, value, marg_err):
    - surrogate:对 alpha 可微(envelope 定理,Feydy et al. 2019:∇_α S = f^{αβ}−f^{αα},
      potential 以 no_grad 求出后固定,⟨·,α⟩ 即得正确梯度,避免 unroll 的 O(iters·G²) 显存)。
    - value:含 β 侧项的完整散度值(g_bb_dot_b = ⟨g_bb,β⟩ 预计算传入;None 则略去该常数)。
    - tol/extra_max:评估模式,Sinkhorn 迭代到收敛(训练步用默认截断,梯度质量足够)。
    """
    log_alpha = alpha.clamp_min(1e-12).log()
    log_beta = beta.clamp_min(1e-12).log()
    with torch.no_grad():
        f_ab, g_ab, marg_err = sinkhorn_potentials(log_alpha, log_beta, C, sched,
                                                   tol=tol, extra_max=extra_max)
        f_aa = sym_potentials(log_alpha, C, sched)
    surrogate = ((f_ab - f_aa) * alpha).sum(dim=1)
    with torch.no_grad():
        value = surrogate.detach() + (g_ab * beta).sum(dim=1)
        if g_bb_dot_b is not None:
            value = value - g_bb_dot_b
    return surrogate, value, marg_err


def data_self_potentials(beta, C, sched):
    """预计算 ⟨g_bb, β⟩(数据侧自项,训练中恒定)。"""
    with torch.no_grad():
        g_bb = sym_potentials(beta.clamp_min(1e-12).log(), C, sched)
        return (g_bb * beta).sum(dim=1)


# ---------------- 时变字典模型 ----------------

def warp_atoms(rho_img, delta_phys, s_t):
    """atom 平移 pushforward。
    rho_img:(K,1,nh,na) 概率密度图;delta_phys:(K,2) 物理位移(Ma, εHf 单位,记录全跨度);
    s_t:(B,) 归一化时间。返回 (B,K,G) warp 后重归一的密度。"""
    K, _, nh, na = rho_img.shape
    B = s_t.shape[0]
    dev = rho_img.device
    # grid_sample 归一化单位:全轴跨度=2
    dx = 2.0 * delta_phys[:, 0] / (AGE_MAX - AGE_MIN)     # (K,)
    dy = 2.0 * delta_phys[:, 1] / (HF_MAX - HF_MIN)
    d = torch.stack([dx, dy], dim=1)                      # (K,2)
    d_bk = d.unsqueeze(0) * s_t.view(B, 1, 1)             # (B,K,2)
    ys = torch.linspace(-1, 1, nh, device=dev)
    xs = torch.linspace(-1, 1, na, device=dev)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([gx, gy], dim=-1)                  # (nh,na,2), grid_sample 期望 (x,y)
    grid = base.view(1, nh, na, 2) - d_bk.view(B * K, 1, 1, 2)
    inp = rho_img.unsqueeze(0).expand(B, K, 1, nh, na).reshape(B * K, 1, nh, na)
    out = F.grid_sample(inp, grid, mode="bilinear",
                        padding_mode="zeros", align_corners=True)
    out = out.view(B, K, nh * na).clamp_min(1e-12)
    return out / out.sum(dim=2, keepdim=True)


def smoothness_penalty(rho_img):
    """atom 密度 Laplacian 平滑罚(压 speckle;FULL/DRIFT0 共用同一 λ,不偏倚对比)。"""
    dx = rho_img[..., :, 1:] - rho_img[..., :, :-1]
    dy = rho_img[..., 1:, :] - rho_img[..., :-1, :]
    G = rho_img.shape[-1] * rho_img.shape[-2]
    return (dx.pow(2).sum() + dy.pow(2).sum()) * G / rho_img.shape[0]


class TVWDict(torch.nn.Module):
    """时变 Wasserstein 字典:K 个自由 atom + 每 atom 平移漂移 + 每样本混合权重。
    self.delta 存归一化单位(物理值 = delta * HALF_RANGE),使 Adam lr 与其它参数同量级。"""

    def __init__(self, K, nh, na, B, drift_free, seed, init_img=None):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        if init_img is not None:
            base = init_img.clamp_min(1e-8).log().cpu()
            noise = 0.5 * torch.randn(K, nh, na, generator=gen)
            self.logits = torch.nn.Parameter(base.view(1, nh, na) + noise)
        else:
            self.logits = torch.nn.Parameter(torch.randn(K, nh, na, generator=gen))
        self.Wlogits = torch.nn.Parameter(torch.zeros(B, K))
        self.drift_free = drift_free
        if drift_free:
            self.delta = torch.nn.Parameter(torch.zeros(K, 2))
        else:
            self.register_buffer("delta", torch.zeros(K, 2))

    def atoms_img(self):
        K, nh, na = self.logits.shape
        rho = torch.softmax(self.logits.view(K, -1), dim=1)
        return rho.view(K, 1, nh, na)

    def delta_phys(self):
        return self.delta * HALF_RANGE.to(self.delta.device)

    def forward(self, s_t):
        rho_img = self.atoms_img()
        atoms_t = warp_atoms(rho_img, self.delta_phys(), s_t)  # (B,K,G)
        w = torch.softmax(self.Wlogits, dim=1)                 # (B,K)
        alpha = (w.unsqueeze(2) * atoms_t).sum(dim=1)
        alpha = alpha.clamp_min(1e-12)
        return alpha / alpha.sum(dim=1, keepdim=True), w, rho_img


# ---------------- 经典对照:监督 KL-NMF(权重-only,已知字典) ----------------

def kl_nmf_weights(beta, D, n_iter=500):
    """min_w KL(beta || w^T D), w 在单纯形上;Lee-Seung 乘性更新(字典固定)。
    beta:(B,G) torch;D:(K,G) 各行归一。返回 (B,K)。A 线监督 NMF 在本网格上的等价物。"""
    B, G = beta.shape
    K = D.shape[0]
    w = torch.full((B, K), 1.0 / K, device=beta.device)
    Dt = D.clamp_min(1e-12)
    for _ in range(n_iter):
        recon = (w @ Dt).clamp_min(1e-12)                  # (B,G)
        w = w * ((beta / recon) @ Dt.t())
        w = (w.clamp_min(1e-12)) / w.sum(dim=1, keepdim=True)
    return w


# ---------------- 工具 ----------------

def tv_dist(p, q):
    return 0.5 * (p - q).abs().sum(dim=-1)


def match_atoms(rho_learn, rho_true):
    """K=2 标签对齐:按 TV 距离和最小的指派返回 perm(learn->true)。"""
    K = rho_learn.shape[0]
    assert K == 2, "smoke 只支持 K=2"
    d00 = tv_dist(rho_learn[0], rho_true[0]) + tv_dist(rho_learn[1], rho_true[1])
    d01 = tv_dist(rho_learn[0], rho_true[1]) + tv_dist(rho_learn[1], rho_true[0])
    return [0, 1] if d00 <= d01 else [1, 0]


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
