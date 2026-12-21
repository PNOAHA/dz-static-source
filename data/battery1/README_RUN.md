# H 线 Battery 1 金丝雀相图 — 容器 4 卡运行说明

## 是什么

Battery 1 的第一波：4 卡并行铺一个 **K=2 可识别性相图切片**——(源重叠 ρ × 漂移幅度 δ) 网格，
每格点已知 ground-truth 合成数据，FULL(可漂移) vs DRIFT0(静态字典) 各多 restart，测 drift 恢复精度
+ held-out 分离度 → 画可识别/简并边界。**同时充当放大版 go/no-go**：

- 相图**既有可识别格点又有简并格点**（有边界）→ GO，是论文第一张核心图，值得上全量 Battery 1。
- 全格点都可识别 → 合成太容易，需加大重叠范围（改 `A_NEAR` 更逼近 B）。
- 全格点都简并 → 方法/正则有问题，回去调（不是无脑上全量）。

## 前置（吃过的坑，务必核对）

1. **GPU 必须 4 卡**（这一波要满载）：建实例时资源选择 GPU(卡)=4，建完看资源信息是 `…|4卡`。
2. 先验证卡认出来：`python -c "import torch; print(torch.cuda.device_count())"` 应为 4。
3. **nohup 必须 `python -u`**，否则 stdout 块缓冲、log 长时间看着空（其实在跑）。

## 步骤

1. 上传**两个文件**到容器 `/private/battery1/`：`phase_canary.py` + `tvw_common.py`（从
   `gpu_smoke/` 拷一份到本目录，使 runner 自包含）。
2. 容器终端：
   ```bash
   cd /private/battery1
   python -c "import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))"  # 应 4 NVIDIA L20
   nohup python -u phase_canary.py --preset canary --world 4 --out out_canary > canary.log 2>&1 &
   tail -f canary.log
   ```
   `canary` 档 = 7×7=49 格 × restart 3，4 卡并行，预计 **~3–5 h**。想先 1 小时快检：`--preset quick`（5×5×2）。
3. 监控：另开终端 `nvidia-smi`，应看到 **4 张卡都在 ~99%**（容器内看不到进程名是正常的 PID 隔离）。
4. 断点续：每格点落 `out_canary/cell_ii_jj.npz`，中断重跑自动 skip 已完成格点。
5. 跑完取 `out_canary/fig_phase_canary.png` + `phase_report.txt` 回来给 LN Read 判 GO/REVIEW。

## 规模档

| 档 | 网格 | restart | grid | 4 卡墙钟 |
|---|---|---|---|---|
| `canary` | 7×7=49 | 3 | 64×16 | ~3–5 h |
| `quick` | 5×5=25 | 2 | 48×12 | ~1 h |
| `tiny` | 3×3=9 | 1 | 32×8 | 本地 CPU 验证(单进程) |

## 与全量 Battery 1 的关系

金丝雀 = 全量的一个 2D 切片（K=2 固定、只扫 ρ×δ、mixing 场景固定、N 固定）。GO 后全量再加轴：
K∈{2,3,4}、mixing 方差、N（每样本粒数）、噪声——那才是 6–8 周、真·收敛曲线论证的主算力块。
金丝雀先证"这个切片有可识别边界"，避免直接烧 6–8 周在未验证的模型上。

## 环境

torch 2.4.1 / CUDA 12.4 / py3.12 容器，零新依赖（torch/numpy/scipy/matplotlib 自带）。
输出全落 `/private`（停机不清空）。多进程用 spawn（CUDA 要求），每卡一 worker 绑 rank。
