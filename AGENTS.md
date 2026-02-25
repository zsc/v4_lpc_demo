下面先就你的建模思路做“合理性评论 + 风险点/可行改造”，然后把它整理成 **gemini-cli / codex 可直接照着实现的 SPEC（Markdown）**。

---

## 1) 方案是否合理：总体可行，但要正视三个核心难点

### 你在做什么（用一句话概括）

你在做一种 **“时变（TV）LPC/ARMA 滤波器 + 卷积稀疏字典驱动”的联合辨识**：

* **滤波器**表示声道/系统（极点，LPC；可选零点以表示反共振）。
* **驱动信号**不是传统“LPC residual/excitation”，而是 **“字典原子 d_k 与稀疏脉冲序列 s_k 做卷积后相加”** 的结构化潜变量。
* 用 **TV（总变差）**约束滤波器系数随时间的变化（鼓励分段常数/缓慢变化），再用 **overlap-add**平滑重构。

这个方向在信号处理上是合理的：

* TV 对时变谱包络（formant 近似分段稳定）很契合；
* 卷积稀疏（CSC）对“稀疏触发的短时事件/脉冲 + 固定形状核”很自然；
* 引零点（ARMA）确实能更好拟合鼻音反共振（antiresonance）。

### 关键提醒 1：**全局不是凸的**，“近似凸”只能指子问题

你说“LPC 系数上加 TV 变成近似凸优化（收敛快）”，这里要精准一点：

* **如果驱动 u(t) 固定**，那么每帧（或全帧序列）的 **AR/ARMA 系数**在“平方误差 + TV”下是一个标准的 **凸问题（fused-lasso / TV-regularized LS）**。✅
* **如果滤波器固定**，那么求稀疏激活（CSC）也是 **凸问题（L1 + 二次项）**。✅
* 但你要 **同时学滤波器 + 稀疏激活（甚至再学字典）**，就会出现典型的 **双线性/多线性耦合**，整体必然 **非凸**，只能靠交替最小化（alternating / block coordinate descent）去找局部最优。✅可做，但要承认它不是“真的凸”。

所以比较准确的说法是：

> “我们把问题拆成两个（或三个）**凸子问题**交替求解，因而每步收敛快、可 GPU 化；整体收敛到部解。”

### 关键提醒 2：**可辨识性（identifiability）与“互相偷解释”风险**

你的模型自由度很大，最常见的坏情况是：

* 字典/稀疏项去拟合声道效应（把 formant 结构偷进 source），
* 或滤波器去解释本该由 source 表达的瞬态脉冲，
  最终两者互相抢功，导致参数“看起来很好拟合”，但语义上不稳定。

必须加一些**硬约束/规范化**来减少歧义，比如：

* 固定 **A(z) 的首项 a0=1**；
* 对 **B(z) 固定 b0=1**（否则 B 与 u 会有尺度不唯一）；
* 字典原子 **单位范数**；
* 稀疏项之外最好再加一个 **“稠密/噪声底”**（例如一个 L2 的 residual component）来覆盖无声/擦音段，否则 CSC 会被迫用很多脉冲去硬拟合噪声。

### 关键提醒 3：**AR 稳定性约束 vs 凸性**

TV-LS 求出来的 LPC 系数可能产生不稳定极点（尤其是短帧、噪声段）。
稳定性约束对 AR 系数空间一般是非凸的；但工程常用两种折中：

1. **先不约束**（保持子问题凸），求出 a_t 后做 **稳定性投影/后处理**：

* 将 LPC → 反射系数（PARCOR），把 |k_i| 裁剪到 < 1-ε，再转回 LPC。
  这一步不保证全局最优，但通常很有效，且实现简单。

2. 直接在 **PARCOR 空间**优化并加 box 约束 |k|<1：

* 这会让“预测误差项”对变量变成非线性，整体就不再凸，但更稳定。

如果你追求“近似凸 + 快收敛”，建议走 **方案 1**：凸子问题 + 稳定性投影。

### “不假设 source = excitation”这条要求：可以满足

你强调不要用 “source = excitation（残差）”，我理解为：

* 不要把 **A(z) 逆滤波后的残差**直接当作源（那基本等价于把信息几乎原样泄漏/复原）。

你的结构化 source（CSC）本质是在做一个受限的潜变量 u：

* u 必须落在 “字典卷积稀疏” 的集合里，
* 这就不是简单 residual 了。
  只要实现时 **不输出/不存** 直接 residual，并且 **求 s/u 是通过优化**而不是直接逆滤波一把梭，就符合你的约束意图。

---

# 2) 可执行 SPEC（gemini-cli / codex 用）：TV-LPC/ARMA + 卷积稀疏驱动联合辨识

> 下面这份 SPEC 假设使用 **Python + PyTorch（CUDA）** 实现，强调可 GPU 加速、模块化、可测试。
> 默认：字典 D 先固定（可选再做字典学习扩展）。

---

## SPEC: TV-LPC/ARMA + Sparse Convolutional Dictionary Triggered Source Identification

### 0. 项目名称

`tvlpc_csc_id`

### 1. 目标与范围

#### 1.1 目标

给定单通道 wav 音频 `y[n]`，学习：

1. **时变滤波器参数**（每帧一组）

   * AR（LPC，极点）系数 `a_t ∈ R^p`
   * 可选 ARMA：加入零点（FIR）系数 `b_t ∈ R^{q+1}`，并固定 `b_{t,0}=1`
2. **结构化驱动信号** `u[n]`，满足卷积稀疏生成：

   * `u = Σ_{k=1..K} d_k * s_k`
   * `d_k` 为给定字典原子（短核，长度 `L`）
   * `s_k[n]` 为时间序列，要求 **稀疏**（L1）且允许多原子同时激活但总体稀疏
3. **重构信号** `ŷ[n]`，采用逐帧估计 + **overlap-add** 平滑合成输出

#### 1.2 关键约束（必须满足）

* **不允许**把 `source = inverse_filter(y)` 或 `excitation = LPC residual` 直接作为输出或训练监督。
* `a0=1`（AR 多项式首项固定）
* 若启用零点：`b0=1`（避免与 u 的尺度歧义）
* 字典原子 `d_k` 需归一化到单位 L2 范数
* 端到端支持 GPU（若可用 CUDA）

#### 1.3 非目标（明确不做）

* 不做语音识别/说话人识别
* 不保证全局最优（整体非凸），只保证每个子问题凸并稳定迭代到局部解
* 不承诺字典一定可从单个 wav 稳定学出（字典学习作为可选扩展）

---

### 2. 数据与接口

#### 2.1 输入

* `input_wav`: 路径，单声道或多声道（多声道则转单声道）
* 参数：

  * `sr_target`：重采样采样率（默认 16000）
  * `frame_len`：分析帧长 N（例如 512 或 1024）
  * `hop_len`：帧移 H（例如 N/4）
  * `window`：Hann（要求满足 COLA 以便 OLA）
  * `p`：AR 阶数（LPC 极点数）
  * `q`：零点阶数（ARMA numerator 阶数，q=0 表示纯 AR）
  * `K`：字典原子数量
  * `atom_len`：字典核长度 L（短核，如 32~128）
  * 正则项：

    * `lambda_s`：稀疏 L1
    * `lambda_tv_a`：AR 系数随时间 TV
    * `lambda_tv_b`：零点系数随时间 TV（可选）
    * `lambda_u_l2`：可选的 u 的 L2（覆盖无声噪声底）
  * 优化：

    * `outer_iters`：外层交替次数
    * `csc_iters`：每次 CSC 内迭代次数
    * `tv_admm_iters`：TV-ADMM 迭代次数
    * `rho`：ADMM penalty
    * `eps_stable`：稳定性投影裁剪阈值（如 1e-3）

#### 2.2 输出（写到 output_dir）

* `params.npz`（或多个 .pt/.npy）包含：

  * `a`: shape `[T, p]`
  * `b`: shape `[T, q+1]`（若 q>0）
  * `s`: shape `[T, K, N]`（或 `[K, total_len]` 的全局表示，需清晰定义）
  * `u`: 驱动信号（可选保存；若涉及泄漏担忧，可只保存 s）
* `recon.wav`: 重构音频 `ŷ`
* `residual.wav`（可选）：建模误差 `y-ŷ`（注意：这不是 LPC residual/excitation）
* `report.json`: 记录配置、loss 曲线、迭代日志
* 可选可视化：`a_plot.png`, `s_sparsity_plot.png` 等

---

### 3. 数学模型（核心）

#### 3.1 分帧表示

对重采样后的信号 `y[n]` 做分帧：

* 帧索引 `t = 1..T`
* 帧内样本 `n = 0..N-1`
* 窗函数 `w[n]`
* `y_t[n] = y[t*H + n] * w[n]`

#### 3.2 驱动生成（卷积稀疏）

定义字典原子 `d_k`（长度 L），激活序列 `s_{t,k}`（长度 N，对应每帧内部；或定义为全局序列再切片）：

* `u_t = Σ_k d_k * s_{t,k}`
  卷积为 1D（same 长度，需定义 padding 策略：推荐 “valid on frame then center-crop” 或 “same with reflect padding”）

#### 3.3 滤波器（AR / ARMA）与观测

采用差分方程形式（每帧系数常数）：

**ARMA：**

* `y_t[n] + Σ_{i=1..p} a_t[i] y_t[n-i] = Σ_{j=0..q} b_t[j] u_t[n-j] + e_t[n]`
* 约束：`a_t0 = 1`（隐含），`b_t[0] = 1`

纯 AR（LPC）是 q=0 且 `b_t[0]=1`。

#### 3.4 优化目标（交替最小化）

整体目标（非凸）：

`min_{a,b,s} Σ_t 0.5 || y_t - ARMA(u_t; a_t, b_t) ||_2^2`
` + lambda_s * Σ_t Σ_k ||s_{t,k}||_1`
` + lambda_tv_a * TV_t(a)`
` + lambda_tv_b * TV_t(b)`
` + lambda_u_l2 * ||u||_2^2 (optional)`

其中 TV_t 表示沿帧方向的 1D TV（推荐对每个系数做 L1 差分）：

* `TV_t(a) = Σ_{t=2..T} ||a_t - a_{t-1}||_1`

---

### 4. 求解策略（必须按此实现）

#### 4.1 总体框架：两块凸子问题交替

外层迭代 `iter = 1..outer_iters`：

1. **Sparse code update（CSC 子问题，凸）**：给定 `(a_t, b_t)`，求 `s_{t,k}`（进而得到 u）
2. **Filter update（TV-LS 子问题，凸）**：给定 `u_t`，求 `a_t, b_t`（带 TV）

并在每个外层迭代末尾做：

* 可选：AR 稳定性投影（PARCOR 裁剪）

---

### 4.2 子问题 A：给定滤波器，求稀疏激活（CSC）

为了避免source=excitation”，这里 **不直接**用 inverse-filter residual 当 u；而是构造一个“目标信号”，并强制其只能由字典卷积稀疏表示。

做法（推荐实现路径）：

* 把 ARMA 方程改写为：

  * `r_t = A_t(z) y_t`  （对 y 做 AR 滤波得到 r）
  * 目标逼近：`r_t ≈ B_t(z) u_t = B_t(z) Σ_k d_k * s_{t,k}`
* 定义 **有效字典核**：`g_{t,k} = B_t(z) d_k`（FIR 与原子卷积）
* 得到标准 CSC：

  * `min_{s_t} 0.5 || r_t - Σ_k g_{t,k} * s_{t,k} ||_2^2 + lambda_s Σ_k ||s_{t,k}||_1`

实现要求：

* 用 **FISTA 或 ADMM** 解 CSC
* 卷积计算用 **FFT（torch.fft）**，支持 batch（按帧并行）与 CUDA
* 输出 `s_{t,k}` 与 `u_t = Σ_k d_k * s_{t,k}`

稀疏度扩展（可选但建议留接口）：

* 支持 `L1`（默认）
* 可选 `Group sparsity`：对每个时间点的 `[s_{t,1}[n],...,s_{t,K}[n]]` 做 `L2,1`（鼓励同一时刻激活少量原子）

---

### 4.3 子问题 B：给定 u，求 TV-AR/ARMA 系数（TV-regularized LS）

固定 `u_t` 后，差分方程对系数是线性的。对每个帧构建回归：

对 `n = max(p,q)..N-1`：

* 目标：`y_t[n]`
* 特征向量：

  * `phi_t[n] = [ -y_t[n-1], ..., -y_t[n-p], u_t[n], u_t[n-1], ..., u_t[n-q] ]`
* 系数向量：

  * `theta_t = [ a_t[1..p], b_t[0..q] ]`

则：

* `y_t_vec = Phi_t * theta_t + e_t`

全序列 TV-LS：

* `min_{theta_1..T} Σ_t 0.5||y_t - Phi_t theta_t||_2^2 + lambda_tv * Σ_{t=2..T} ||theta_t - theta_{t-1}||_1`

实现要求：

* 用 **ADMM** 实现 TV（fused lasso）：

  * 变量分裂：`delta_t = theta_t - theta_{t-1}`
  * `delta` 的更新为 soft-threshold（L1 prox）
  * `theta_t` 更新为每帧一个小型线性方程（维度 m = p+q+1），用 `torch.linalg.cholesky/solve` 做 batched 求解（GPU）
* 强制约束：

  * `b0 = 1`：实现方式是从变量中移除 b0（固定值），或在回归中把对应列移到常数项里
  * `a0=1`：同理（AR 标准形式不把 a0 当变量）

---

### 4.4 稳定性处理（建议默认开启）

在每次 filter update 后：

* 将每帧 `a_t` 转换为 PARCOR/reflection coefficients
* 裁剪：`k_i = clamp(k_i, -(1-eps), +(1-eps))`
* 转回 `a_t`

实现要求：

* 提供 `--no_stability_proj` 关闭该步骤

---

### 5. 重构与 overlap-add

#### 5.1 帧内重构

对每帧得到 `u_t` 与 `(a_t,b_t)`，生成 `ŷ_t`：

* 方式 A（推荐）：用差分方程递推生成 `ŷ_t`
* 方式 B：实现 `H_t(z)=B_t(z)/A_t(z)` 的 IIR filtering（注意数值稳定）

#### 5.2 Overlap-add

* 合成帧：`ŷ_frame = ŷ_t * w_syn[n]`
* 重叠相加：`ŷ[n] = Σ_t ŷ_frame[t, n - tH]`
* 必须保证 `(w_analysis, w_syn, hop)` 满足 COLA（默认 Hann + 1/4 hop）

---

### 6. 初始化策略（必须实现，影响收敛）

为了避免陷入坏局部解，初始化要明确：

* `a_t`：用标准 LPC（autocorr/Burg）对每帧单独估计，得到初值
* `b_t`：默认 `b=[1,0,...,0]`
* `s_{t,k}`：全零或用一次简单匹配追踪（可选）
* 字典 `d_k`：

  * 默认：预定义（例如多尺度短脉冲、Gabor、小波样式、或用户提供 npy）
  * 要求归一化

---

### 7. 工程实现细节

#### 7.1 技术栈

* Python 3.10+
* PyTorch（CUDA 可选）
* torchaudio（读写 wav、重采样）
* numpy
* tqdm（进度条）
* （可选）matplotlib（画图）

#### 7.2 模块划分（建议目录结构）

```
tvlpc_csc_id/
  cli.py
  config.py
  audio_io.py
  framing.py
  lpc_init.py
  csc/
    fista.py
    fft_conv.py
    soft_threshold.py
  tvls/
    admm.py
    build_regression.py
    stability_proj.py
  synth.py
  metrics.py
  tests/
    test_framing_cola.py
    test_csc_shapes.py
    test_tv_admm.py
    test_synthetic_recovery.py
```

#### 7.3 GPU 策略

* 帧 batch 化：`[T, N]` 一次放 GPU（若内存不够，按块处理）
* CSC 用 FFT 卷积：尽量避免 Python 循环
* TV-ADMM 中每帧求解的矩阵维度很小（~20），也可 GPU batched solve

#### 7.4 长音频分块（必须支持）

当 `T` 很大：

* 以 block 为单位处理（例如每块 200~1000 帧）
* 相邻 block 需要在 TV 上“接起来”：

  * 简化做法：block 边界处用上一块最后的 `theta` 作为下一块 TV 的初值/锚点
  * 或者 block 间保留 overlap 帧并丢弃边缘（类似 OLA 思路）

---

### 8. CLI 设计（必须实现）

#### 8.1 命令

* `run`: 端到端估计 + 重构
* `dump`: 只导出参数，不重构（可选）
* `recon`: 用已保存参数重构（可选）

#### 8.2 示例

```bash
python -m tvlpc_csc_id.cli run \
  --input input.wav \
  --output out_dir \
  --sr_target 16000 \
  --frame_len 512 --hop_len 128 \
  --p 16 --q 4 \
  --K 32 --atom_len 64 \
  --lambda_s 0.02 \
  --lambda_tv_a 0.1 \
  --lambda_tv_b 0.05 \
  --outer_iters 10 \
  --csc_iters 50 \
  --tv_admm_iters 50 \
  --device cuda
```

---

### 9. 验收标准（Acceptance Criteria）

1. **正确性**

* 能在任意输入 wav 上跑通，不崩溃
* 输出文件齐全：`params + recon.wav + report.json`
* `a` 形状 `[T,p]`，`b` 形状 `[T,q+1]`（若用）
* 稀疏性：`s` 中 0 的比例显著（在 report 中给出 sparsity 指标）

2. **数值稳定**

* 若启用稳定性投影：生成的 IIR 不出现爆炸（recon 不产生 NaN/Inf）
* ADMM/FISTA loss 下降或稳定（report 里记录每轮）

3. **不泄漏约束**

* 代码中不允许将 `inverse_filter(y)` 的 residual 直接作为 source 输出
* report 中明确记录：u 是通过 CSC 优化得到，而非直接残差

4. **性能**

* CUDA 可用时，关键张量与运算在 GPU 上（report 记录 device 与耗时）

---

### 10. 可选扩展（不影响主验收）

* 字典学习（更新 `d_k`）：在外层迭代增加一步 `d` 更新（会进一步非凸，需加原子归一化与互相关惩罚）
* 激活时间连续性：对 `s_k` 加时间 TV 或 group penalty
* 增加噪声通道：`u = Σ d_k*s_k + v`，对 v 用 L2，覆盖无声段

---

如果你愿意，我也可以把这份 SPEC 再“落地化”成更偏实现的任务清单（把每个模块的输入输出量 shape、padding 约定、FFT 卷积细节、ADMM 更新公式逐条写清），但就你现在的要求，上面的版本已经足够让 gemini-cli/codex 直接按图施工。

