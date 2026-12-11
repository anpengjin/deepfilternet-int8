# DeepFilterNet int8 全流程详解

> 从训练、量化、导出到 C 端推理的完整说明。面向刚接触语音降噪和模型量化的读者。
>

> 模型：DeepFilterNet（ERB + 分组 GRU + 深度滤波）int8 版本
> 采样率：16 kHz；FFT：512 点；帧移：160（10 ms/帧，流式）

---

## 目录

1. [先看全局：三阶段流水线](#1-先看全局三阶段流水线)
2. [基础概念（小白必读）](#2-基础概念小白必读)
3. [信号与张量约定](#3-信号与张量约定)
4. [网络结构逐模块拆解](#4-网络结构逐模块拆解)
5. [训练流程与参数](#5-训练流程与参数)
6. [量化原理（核心）](#6-量化原理核心)
7. [量化参数总表](#7-量化参数总表)
8. [参数包 v2 逐字节格式](#8-参数包-v2-逐字节格式)
9. [C 端怎么用](#9-c-端怎么用)
10. [C 代码逐文件讲解](#10-c-代码逐文件讲解)
11. [C 端内存布局与完整通路](#11-c-端内存布局与完整通路)
12. [数值一致性验证](#12-数值一致性验证)
13. [常见问题与调参建议](#13-常见问题与调参建议)
14. [术语表](#14-术语表)

---

## 1. 先看全局：三阶段流水线

整个系统分成三段，**训练端和部署端必须使用完全相同的 STFT、ERB、归一化和数值约定**，否则模型效果会明显变差。

```
┌──────────────────────── Python 训练端 ────────────────────────┐
│  干净语音 + 噪声                                               │
│      │                                                         │
│      ├─► STFT(512/160, hann, center=True, reflect)             │
│      │        │                                                 │
│      │        ├─► ERB 32 带能量 ─► log ─► 归一化 ─► int8 特征   │
│      │        │                                                 │
│      │        └─► 复数谱（训练时只用于算损失）                  │
│      │                                                         │
│      └─► DeepFilterNet(浮点) ─► 幅度 mask + DF 系数             │
│                │                                               │
│                ├─► 浮点训练（12 epoch）                         │
│                ├─► 折叠 BN                                      │
│                ├─► 校准（统计激活范围，确定所有 scale）          │
│                ├─► QAT 量化感知训练（8 epoch）                  │
│                └─► best_qat.pt                                  │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────── 导出端 ────────────────────────────────┐
│  best_qat.pt                                                   │
│    │                                                           │
│    ├─► 权重 per-tensor 量化 → int8 + 标量 scale                │
│    ├─► 偏置重标定 → int32                                       │
│    ├─► 激活函数离散化 → 256 项 int8 LUT                        │
│    ├─► ERB 矩阵、归一化参数、所有 scale 写入头部                │
│    └─► dfn_int8.bin（约 922 KB）                               │
└────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────── C 端 ──────────────────────────────────┐
│  WAV(16k mono)                                                 │
│    │                                                           │
│    ├─► audio_api_get_size  → 规划内存池                        │
│    ├─► audio_api_init      → 加载参数包（运行期零 malloc）      │
│    ├─► audio_api_apply（每 10 ms 一拍）→ audio_api_flush 排空   │
│    │      ├─ STFT 分析（复数谱）                               │
│    │      ├─ ERB → int8 → 编码器 → GRU → 解码器 → mask/DF      │
│    │      ├─ 深度滤波（复数域）                                 │
│    │      └─ iSTFT 合成                                        │
│    └─► WAV 输出                                                │
└────────────────────────────────────────────────────────────────┘
```

**一句话总结**：训练端把“怎么降噪”学进权重；导出端把浮点权重和激活范围压成 int8 查表；C 端用整数加法和查表完成同样的计算。

---

## 2. 基础概念（小白必读）

### 2.1 采样率与帧

- **采样率 16 kHz**：每秒 16000 个采样点。20 ms 就是 320 点。
- **STFT（短时傅里叶变换）**：把长音频切成很多短帧，每帧做 FFT，得到“这一小段时间里各频率的强度”。
- **帧长 $n_{\mathrm{fft}}=512$**：每帧 512 点（32 ms）。
- **帧移 $hop=160$**：每 160 点（10 ms）取一帧，相邻帧重叠 352 点（70%）。10 ms 是语音处理的常用帧移，也让流式推理的块粒度更细。
- **频点数 $F = n_{\mathrm{fft}}/2 + 1 = 257$**：实数 FFT 的对称性使有效频点只有一半加 DC。
- **帧数 $T = 1 + n_{\mathrm{samples}}/160$**：`center=True` 时两端补零/反射，保证覆盖整段音频。

### 2.2 复数谱

FFT 的每个频点结果是复数 $X = re + i \cdot im$：

- $|X| = \sqrt{re^2 + im^2}$：幅度，表示该频率有多强；
- $\angle X = \operatorname{atan2}(im, re)$：相位，表示波形在该频率上的“位置”。

降噪模型通常只预测**幅度掩码**，相位沿用带噪信号；DeepFilterNet 的低频段还会预测复数滤波器系数，同时修正幅度和相位。

### 2.3 ERB 频带

人耳对低频更敏感、高频更迟钝。ERB（Equivalent Rectangular Bandwidth）把 257 个线性频点合并成 32 个“感知上均匀”的频带。这样模型输入从 257 降到 32，计算量大幅下降。

### 2.4 什么是 int8 量化

浮点数 `x` 用整数 `q` 近似表示：

$$
q = \operatorname{clamp}(\operatorname{round}(x/s),\,-127,\,127),\qquad x \approx q \cdot s
$$

- `s`（scale）是“一个整数代表多少浮点值”；
- $[-127,\ 127]$ 是 int8 对称量化的范围（不用 -128，保证正负对称）；
- `round` 是四舍五入；
- `clamp` 防止溢出。

例子：$s=0.01$，$x=0.123$ → $q=\operatorname{round}(12.3)=12$ → 还原 $0.12$，误差 0.003。

### 2.5 per-tensor 与 per-channel

- **per-tensor**：整个张量共用**一个** scale。省内存、C 端最简单。
- **per-channel**：每个输出通道一个 scale，精度更高，但 C 端要多存多算。

本工程按你的要求：**卷积权重和激活全部 per-tensor**；只有偏置是 int32（不占 scale）。

### 2.6 什么是 QAT

- **PTQ（训练后量化）**：模型训练完，直接量化，简单但可能掉点。
- **QAT（量化感知训练）**：训练时就模拟量化误差（前向用“量化后再反量化”的值，反向用直通梯度），让权重提前适应误差。

本工程流程是：**浮点训练 → 折叠 BN → 校准 → QAT**。

### 2.7 什么是 STE

`round()` 的导数几乎处处为 0，无法反向传播。STE（Straight-Through Estimator）的做法是：

```
前向：y = round(x)
反向：dy/dx = 1   （假装 round 是恒等函数）
```

这样梯度能“直通”过去，训练才能继续。

### 2.8 什么是 LUT

激活函数（sigmoid/tanh/ELU/ReLU）在 int8 域只有 256 种可能输入（-128..127）。可以**提前把所有结果算好**，存成 256 字节的表：

```
LUT[q + 128] = 激活(q * s_in) / s_out  再取整到 int8
```

C 端只需一次数组下标，不用算 `exp`、`tanh`，又快又省。

### 2.9 什么是 BN 折叠

卷积后常接 BatchNorm。推理时 BN 是一个固定的线性变换：

$$
y = \gamma \cdot \frac{\operatorname{conv}(x) - \text{mean}}{\sqrt{\text{var} + \text{eps}}} + \beta
$$

它可以被“吸收”进卷积的权重和偏置，推理时**完全删掉 BN 层**，不增加任何计算。数学见 [6.6](#66-bn-折叠数学推导)。

### 2.10 卷积在 C 里怎么算

```
acc = bias
for each 输出通道 co:
  for each 输入通道 ci:
    for each 卷积核位置 (kh, kw):
      acc += w[co][ci][kh][kw] * x[ci][h+kh][w+kw]
```

int8 版本里，`w` 和 `x` 都是 int8，乘积累加到 **int32**（不会溢出），最后乘以浮点 `mult` 再取整回 int8。

---

## 3. 信号与张量约定

| 项目 | 值 | 说明 |
|---|---|---|
| 采样率 | 16000 | 输入必须是 16 kHz 单声道 |
| `n_fft` | 512 | FFT 点数 |
| `hop` | 160 | 帧移（10 ms @16 kHz） |
| `win` | 512 | 窗长 = FFT 点数 |
| 窗函数 | 周期 hann | $0.5 - 0.5\cos(2\pi n/512)$ |
| `n_freq` | 257 | $n_{\mathrm{fft}}/2 + 1$ |
| `bands` | 32 | ERB 频带数 |
| `T` | $1 + n_{\mathrm{samples}}/hop$ | 帧数 |
| 编码器频率 | 32 → 16 → 8 → 4 | 3 次频率 stride=2 |
| 解码器频率 | 4 → 8 → 16 → 32 | 3 次频率上采样 |
| GRU | 2 组 × 2 层，hidden=128 | 输入 256/组 |
| DF | 5 阶，96 个低频 bin | 输出 960 通道 |
| 参数量 | 约 89.7 万 | 权重 int8 约 880 KB |

### 3.1 内存布局

C 端特征图统一为 **通道优先**：

```
x[c][h][w] 的地址 = ((c * H) + h) * W + w
```

其中 `h` 是频率、`w` 是时间。**最内层是 `w`（时间），所以同一通道、同一频点在时间方向上是连续的**；不同通道之间相隔 `H*W` 个元素，并不连续。

举个例子，设 $C=2,\ H=2,\ W=3$：

```
地址:      0  1  2 | 3  4  5 | 6  7  8 | 9 10 11
内容:     c0h0t0 c0h0t1 c0h0t2 | c0h1t0 ... | c1h0t0 ... | c1h1t0 ...
```

- 固定 `(c, h)`，时间 $t=0,1,2$ 落在连续地址 `0,1,2`；
- 固定 `(h, t)`，换通道 `c` 时地址跳 $H \cdot W=6$，**不连续**。

**为什么选这个布局**：卷积是计算大头，它最内层的循环是卷积核宽度 `kw`，也就是时间方向。`x[ci][ih][iw]` 在 `kw` 递增时地址连续，缓存命中率高、编译器也容易向量化。同时它与 PyTorch 的 `[C][H][W]` 特征图和 `[cout][cin][kh][kw]` 权重布局完全一致，导出时不需要转置。

**GRU 需要一次 gather**：GRU 是逐帧处理的，第 `t` 帧需要 `x[c][q][t]`（`c` 为组内通道、`q` 为频率）。这些值在 `[C][H][W]` 里相隔 `W`（换频率）或 `H*W`（换通道），所以 C 端显式做了一次搬运：

```c
/* audio_ainr_model.c：把第 t 帧的 [64][4] 收拢成连续的 256 维 */
xg[cl * encF + q] = f3[((size_t)c * encF + q) * EW + j];
```

每帧只搬 256 字节，32 帧一块共约 8 KB，相对卷积的几百万次乘加可以忽略。用一次小 gather 换卷积的顺序访问，是划算的。

权重布局与 PyTorch 完全一致：

```
w[cout][cin][kh][kw]
```

### 3.2 复数谱布局

`common->spec_re[t*F + f]`、`common->spec_im[t*F + f]`，即 `[T][F]`，时间优先。这与特征图的 `[C][H][W]` 不同，因为 STFT 输出天然是逐帧的。

### 3.3 归一化

训练端对 ERB 能量做：

$$
feat = \frac{\log(erb + 10^{-5}) - \text{norm\_mean}}{\text{norm\_std}}
$$

- $\text{norm\_mean} = -3.8175607$
- $\text{norm\_std} = 4.5098953$

这两个值写在参数包头里，C 端直接读取。

---

## 4. 网络结构逐模块拆解

### 4.1 总体数据流

```
spec_re/im [T][257]
   │
   ├─► ERB 32 带能量 → log → 归一化 → int8 特征 [32][T]
   │
   ├─► 编码器 ConvBlock×3：32→32, 32→64, 64→128
   │      频率 32→16→8→4，时间不变
   │
   ├─► 分组 GRU：把 [128][4] 拆成 2 组，每组 64×4=256 维
   │      2 层，hidden=128，逐帧递推
   │      输出 [256][T]
   │
   ├─► 解码器 ConvBlock×3：256→64（reshape），64→64, 64→32, 32→32
   │      频率 4→8→16→32（最近邻上采样后卷积）
   │
   ├─► mask 头 ConvBlock 32→1：频率 32，sigmoid → mask_erb [32][T]
   │
   ├─► DF 头 LinearBlock 256→960：每帧输出 5×96×2 个系数
   │
   ├─► mask 上采样：mask_erb[32] → mask_lin[257]
   │
   └─► 深度滤波：低频 96 bin 用 5 阶复数滤波，高频用 mask_lin
```

### 4.2 ERB 模块

**目的**：把 257 个线性频点压缩成 32 个 ERB 频带。

**滤波器矩阵**：`M[32][257]`，每个频带是一组三角窗，且**每行归一化**（行和为 1），所以 ERB 能量是加权平均，不是求和。这样能量范围与幅度同量级，便于归一化。

**Slaney ERB 公式**：

```python
hz_to_erb(f) = 21.4 * log10(1 + f / 229)
erb_to_hz(e) = 229 * (10 ** (e / 21.4) - 1)
```

在 0..8000 Hz 上等间隔取 34 个 ERB 边界，得到 33 个频带；去掉最低频带，剩 32 个。每个频带在相邻两个边界之间做三角窗。

**colsum**：$col[f] = \sum_e M[e][f]$，用于把 ERB 域的 mask 还原到线性频点时做归一化：

$$
mask\_lin[f] = \frac{\sum_e M[e][f]\,mask\_erb[e]}{col[f]}
$$

`col[f]` 可能为 0（某些频点不在任何三角窗内），C 端用 `max(col, 1e-8)` 保护。

**能量计算**：

$$
\begin{aligned}
erb[e] &= \sum_f M[e][f]\,|X[f]| \\
feat[e] &= \frac{\log(erb[e] + 10^{-5}) - \text{mean}}{\text{std}}
\end{aligned}
$$

注意是幅度 $|X|$，不是功率 $|X|^2$。训练和 C 端必须一致。

### 4.3 编码器

3 个 `ConvBlock`：

| 层 | 输入 | 输出 | 卷积 | 频率 stride | 激活 |
|---|---|---|---|---|---|
| enc0 | 1×32 | 32×16 | 3×3, pad 1 | 2 | ELU |
| enc1 | 32×16 | 64×8 | 3×3, pad 1 | 2 | ELU |
| enc2 | 64×8 | 128×4 | 3×3, pad 1 | 2 | ELU |

每个 `ConvBlock` 的结构：

```
x → [可选 2× 频率上采样] → Conv2d → BN → 量化(s_q) → ELU → 量化(s_out)
```

**为什么频率降采样**：频率维从 32 降到 4，时间维不变，后续 GRU 只需在 4 个频率位置上递推，计算量可控。

### 4.4 分组 GRU

编码器输出 `[128][4][T]`。把它按通道分成 2 组，每组 64 通道 × 4 频率 = **256 维**输入。

- 2 层，每层 2 组，共 4 个 GRU 单元；
- hidden = 128；
- 每组独立递推，组间不交换信息；
- 第 2 层的输入是第 1 层同组的 hidden；
- 所有组、所有层**共享一个激活 scale `s_g`**，这样每组输出可以直接 concat。

**单步 GRU 公式**：

```
zr = W_zr · [x, h] + b_zr          # 2*hidden 维
z, r = split(zr)
z = sigmoid(z)
r = sigmoid(r)

rh = r * h
n = tanh(W_n · [x, rh] + b_n)      # hidden 维

h_new = (1 - z) * n + z * h
```

**输出**：$2 \times 128 = 256$ 维/帧，reshape 成 `[64][4][T]` 送解码器。

### 4.5 解码器

| 层 | 输入 | 输出 | 卷积 | 频率操作 | 激活 |
|---|---|---|---|---|---|
| dec0 | 256×4 | 64×8 | 3×3 | 先 2× 上采样 | ELU |
| dec1 | 64×8 | 32×16 | 3×3 | 先 2× 上采样 | ELU |
| dec2 | 32×16 | 32×32 | 3×3 | 先 2× 上采样 | ELU |

上采样用**最近邻**（每个值复制 2 份），与 PyTorch `F.interpolate(scale_factor=(2,1), mode='nearest')` 一致。C 端的映射是 `r >> 1`（整数除 2）。

### 4.6 mask 头

ConvBlock $32 \to 1$，$k=1$，频率保持 32：

```
logits[1][32][T] → sigmoid → mask_erb[32][T] ∈ (0,1)
```

sigmoid 用 LUT 实现，输出 scale 为 `mask_scale`。

### 4.7 DF 系数头

LinearBlock $256 \to 960$，逐帧计算，identity 激活：

$$
coef[j][t] = W[j] \cdot dec0[:,t] + b[j],\quad j=0,\dots,959
$$

960 = $5 \times 96 \times 2$（阶 × bin × 实部/虚部）。

**系数布局**（导出和 C 端一致）：

```
coef[t][i][b][re/im]
```

即对每一帧 `t`，先存 5 个阶数，每个阶数存 96 个 bin，每个 bin 存实部、虚部。

### 4.8 mask 上采样

把 32 带 mask 还原到 257 个线性频点：

$$
mask\_lin[f][t] = \frac{\sum_e M[e][f]\,mask\_erb[e][t]}{\max(col[f],\,10^{-8})}
$$

### 4.9 深度滤波

对低频 $b < 96$，用 5 阶复数 FIR 滤波：

$$
Y[b][t] = \sum_{i=0}^{4} (cr[i] + j\,ci[i]) \cdot X[b][t-i]
$$

- $t-i < 0$ 时补零；
- 复数乘法：$(a+jb)(c+jd) = (ac-bd) + j(ad+bc)$。

对高频 $b \ge 96$，直接用实数 mask：

$$
Y[b][t] = mask\_lin[b][t] \cdot X[b][t]
$$

最后把 **bin 0（DC）和 bin 256（Nyquist）的虚部置 0**，保证 iSTFT 输出是实数信号。

---

## 5. 训练流程与参数

### 5.1 数据

- **数据根目录**：`D:\learning\Anpj\100_data\Demand\DS_10283_2791`。
- **训练样本**：干净语音 + 噪声随机混合，按随机 SNR 生成带噪输入。
- **验证/测试**：固定配对的 16 kHz 单声道 WAV（p226/p227 说话人，默认 30 条），便于复现。
- **裁剪**：默认 2 秒（`crop_sec=2.0`），即 32000 采样点、126 帧左右。
- **归一化统计**：在训练集上统计 `log(erb+1e-5)` 的均值和标准差。

### 5.2 损失函数

$$
loss = \mathrm{L1}\big(\log(1+|\hat{S}|),\ \log(1+|S|)\big) + w_{sdr}\cdot\big(-\text{SI-SDR}(\hat{s}, s)\big)
$$

- **log-mag L1**：在压缩后的幅度谱上做 L1，关注整体谱形；
- **SI-SDR**：尺度不变的信噪比，关注时域听感；
- `sdr_weight=0.02`：辅助项权重，避免压制主损失。

### 5.3 默认超参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `epochs` | 12 | 浮点训练轮数 |
| `qat_epochs` | 8 | QAT 轮数 |
| `steps` | 300 | 每轮训练 step |
| `batch` | 8 | 批大小 |
| `lr` | 2e-3 | 浮点学习率 |
| `qat_lr` | 2e-4 | QAT 学习率（更小，避免 scale 抖动） |
| `weight_decay` | 1e-4 | AdamW 权重衰减 |
| `betas` | (0.9, 0.98) | AdamW |
| `warmup` | 浮点 100 / QAT 50 | 线性 warmup |
| `scheduler` | cosine | 余弦退火 |
| `grad_clip` | 5.0 | 梯度裁剪 |
| `sdr_weight` | 0.02 | SI-SDR 辅助损失权重 |
| `calib_batches` | 20 | 校准批数 |
| `crop_sec` | 2.0 | 训练裁剪长度 |

### 5.4 训练四步

#### 第 1 步：浮点训练

正常训练浮点模型，保存 `best_float.pt`。验证指标是 SI-SDR。

#### 第 2 步：折叠 BN

遍历所有 `ConvBlock`，把 BN 吸收进卷积：

```python
scale = gamma / sqrt(running_var + eps)
W' = W * scale
b' = (b - running_mean) * scale + beta
```

然后把 `self.bn = None`。之后模型结构里不再有 BN。

#### 第 3 步：校准

- 把所有权重量化器设为 `calib` 模式；
- 把激活量化器设为 `calib`，记录每个激活的最大绝对值；
- 跑 20 个 batch 的**真实训练分布**特征；
- 结束后：
  - 激活 $s = amax/127$；
  - 权重 `s` 用权重幅值统计初始化。

这一步决定了所有 scale 的初值。

#### 第 4 步：QAT

- 所有量化器切到 `qat` 模式；
- 前向：$q = \operatorname{clamp}(\operatorname{round}(x/s),\,-127,\,127)$，返回 `x + (q*s - x).detach()`；
- 反向：梯度直通给权重/激活，**scale 冻结**（详见 6.4）；
- 保存 `best_qat.pt`。

### 5.5 checkpoint 里有什么

```
{
  "model": state_dict,
  "audio": {...},          # 16k/512/160
  "model_cfg": {...},      # bands/groups/hidden/df...
  "norm_mean", "norm_std",
  "stage": "float" | "qat",
  "val_sisdr": ...
}
```

导出脚本只依赖这些字段，所以换模型结构时只要改动 `model_cfg`。

---

## 6. 量化原理（核心）

### 6.1 对称线性量化

定义：

$$
\begin{aligned}
Q(x) &= \operatorname{clamp}(\operatorname{round}(x/s),\,-127,\,127) \\
D(q) &= q \cdot s
\end{aligned}
$$

- $s > 0$ 是 step size；
- $x \approx D(Q(x))$；
- 量化误差最大为 $s/2$。

**为什么用 -127 而不是 -128**：正负对称，$-127$ 与 $127$ 关于 0 对称，反量化后不会出现 $-128s$ 这种偏置。

### 6.2 权重量化（per-tensor）

对每个卷积/线性层的全部权重共用一个 `sw`：

$$
\begin{aligned}
q_w &= \operatorname{clamp}(\operatorname{round}(W/s_w),\,-127,\,127) \\
\hat{W} &= q_w \cdot s_w
\end{aligned}
$$

初始化（LSQ 论文的启发式）：

$$
s_w = \frac{2\,\overline{|W|}}{\sqrt{127}}
$$

QAT 前向：

```python
q = clamp(round(W / sw), -127, 127)
return W + (q * sw - W).detach()
```

**为什么 conv 只能用 per-tensor**：这是你明确要求的部署约束。per-tensor 的 C 端实现只需一个浮点 `mult`，不需要每通道 scale 数组；代价是精度略低，但配合 QAT 可以接受。

### 6.3 激活量化（per-tensor）

校准阶段记录 $amax = \max(|x|)$，令：

$$
s = amax/127
$$

QAT 前向与权重相同。C 端在每层输出后乘 `mult` 并取整，得到 `s_q` 域的 int8；激活函数再用 LUT 映射到 `s_out` 域。

### 6.4 关于 LSQ 的实现说明（重要）

严格按 LSQ 论文，`scale` 也应该参与梯度更新，其梯度为：

```
∂L/∂s = Σ g_i * (round(x_i/s) - x_i/s)   （未截断时）
```

本工程的实现（`denoise/dfn_qat.py`）采用更简单的 **STE + 固定 scale**：

```python
return x + (q * s - x).detach()
```

- 对 `x` 的梯度是 1（直通）；
- 对 `s` 的梯度是 0（因为 `q*s` 被 `detach`）。

因此 **scale 在 QAT 阶段是冻结的**，由校准/权重统计确定。这样做的好处：

1. 训练与导出使用完全相同的 scale，不会出现“训练时 scale 漂移、导出时又改回去”的不一致；
2. C 端只需读取一个标量，不需要在推理时更新；
3. 实测 QAT 只比浮点低 0.28 dB，冻结 scale 已经足够。

如果想让 scale 真正可学习，需要把量化写成自定义 `autograd.Function`，在反向里给 `s` 返回上面的梯度。本工程没有启用，避免部署端与训练端 scale 不一致。

### 6.5 BN 折叠数学推导

推理时 BN：

$$
y = \gamma \cdot \frac{z - \text{mean}}{\sqrt{\text{var} + \text{eps}}} + \beta
$$

其中 $z = Wx + b$。令：

$$
k = \gamma / \sqrt{\text{var} + \text{eps}}
$$

则：

$$
\begin{aligned}
y &= k\,(Wx + b - \text{mean}) + \beta \\
  &= (kW)\,x + \big(k(b - \text{mean}) + \beta\big)
\end{aligned}
$$

所以：

$$
\begin{aligned}
W' &= k\,W \\
b' &= k\,(b - \text{mean}) + \beta
\end{aligned}
$$

折叠后 BN 消失，卷积变成带偏置的普通卷积。

**注意**：折叠必须在 QAT 之前、BN 的 `running_mean/running_var` 稳定之后进行。本工程在浮点训练结束后立即折叠。

### 6.6 LUT 激活

#### 为什么需要 LUT

int8 激活函数的输入只有 256 种可能。直接算 `exp`/`tanh` 在 MCU 上很慢，而且结果还要再量化。预计算成表后，C 端只需：

```c
y = lut[q + 128];
```

一次内存访问，零浮点运算（除了生成表）。

#### 表的生成

Python 导出时：

```python
codes = arange(-128, 128)
v = codes * s_in
v = act(v)                       # ELU/ReLU/sigmoid/tanh
q = clip(rint(v / s_out), -127, 127)
lut = int8(q)
```

- 索引是 $q + 128$，把 $[-128,\ 127]$ 映射到 $[0,\ 255]$；
- `s_in` 是激活前的 scale（`s_q`）；
- `s_out` 是激活后的 scale；
- 表长固定 256 字节。

#### ELU 的数值细节

```
elu(x) = x,              x > 0
       = alpha*(exp(x)-1), x <= 0
```

本工程 $\alpha=1.0$。负半轴用 `exp`，正半轴直接透传。

#### sigmoid/tanh 的饱和

当 $|x|$ 很大时，sigmoid 接近 0/1，tanh 接近 ±1。LUT 会把这些值量化到 `0` 或 $\pm127$，这是正常的饱和，不会溢出。

#### LUT 误差

- 输入量化误差：$\pm s_q/2$；
- 输出量化误差：$\pm s_{out}/2$；
- 表长 256 是精确覆盖 int8 输入，不是近似采样。

因此 LUT 本身只引入“输入已量化”带来的误差，不额外引入插值误差。

### 6.7 requant：int32 累加 → int8

卷积累加结果是 int32：

$$
acc = bias_q + \sum q_w\,q_x
$$

它对应的浮点值是 `acc * sw * s_in`。要转成输出 scale `s_q` 的 int8：

$$
q_{pre} = \operatorname{clamp}\big(\operatorname{round}(acc \cdot s_w s_{in}/s_q)\big)
$$

令：

$$
mult = s_w \cdot s_{in}/s_q
$$

则 C 端只需一次乘法和一次取整：

```c
q_pre = clamp_q((int)lrintf((float)acc * mult));
```

**偏置重标定**：

$$
bias_q = \operatorname{round}\!\left(\frac{b}{s_w s_{in}}\right)
$$

这样 `acc` 的单位就是“量化后的整数”，与 `mult` 配套。

**为什么用 `lrintf`**：它按当前舍入模式（默认四舍六入）取整，比 `(int)(x+0.5)` 更准确，也避免负数方向错误。

### 6.8 GRU 的四步量化

GRU 被拆成 4 个可独立量化的步骤，全部在 int8 域完成。

记：

- `s_g`：所有 GRU 输入/hidden 的共享 scale；
- `s_zr`：$W_{zr} \cdot [x,h]$ 激活前的 scale；
- `s_gate`：sigmoid 输出（z、r）的 scale；
- `s_npre`：$W_n \cdot [x,rh]$ 激活前的 scale；
- `s_n`：tanh 输出（n）的 scale。

#### 第 1 步：zr 线性 + sigmoid

```
acc_zr = b_zr_q + Σ W_zr_q * [x_q, h_q]
q_zr = clamp(round(acc_zr * sw_zr * s_g / s_zr))
z = LUT_sig[q_zr[j] + 128]        # j = 0..127
r = LUT_sig[q_zr[128 + j] + 128]  # 同一张表，后 128 个是 r
```

注意 `W_zr` 的输出是 `2*hidden`，前 128 是 z，后 128 是 r。

#### 第 2 步：rh = r * h

`r` 在 `s_gate` 域，`h` 在 `s_g` 域。乘积的浮点值是 `r*s_gate * h*s_g`。要量化到 `s_g`：

$$
\begin{aligned}
q_{rh} &= \operatorname{clamp}\big(\operatorname{round}((r \cdot h)\,s_{gate}s_g/s_g)\big) \\
      &= \operatorname{clamp}\big(\operatorname{round}(r \cdot h \cdot s_{gate})\big)
\end{aligned}
$$

所以 C 端只需乘 `s_gate`：

```c
rh = clamp_q((int)lrintf((float)r * (float)h * s_gate));
```

#### 第 3 步：n 线性 + tanh

```
acc_n = b_n_q + Σ W_n_q * [x_q, q_rh]
q_npre = clamp(round(acc_n * sw_n * s_g / s_npre))
n = LUT_tanh[q_npre + 128]   # 输出 s_n
```

#### 第 4 步：hidden 更新

浮点：

$$
h_{new} = (1 - z\,s_{gate})(n\,s_n) + (z\,s_{gate})(h\,s_g)
$$

量化到 `s_g`：

$$
q_h = \operatorname{clamp}\Big(\operatorname{round}\big((1 - z\,s_{gate})\,n\,(s_n/s_g) + (z\,s_{gate})\,h\big)\Big)
$$

令 $n_{scale} = s_n/s_g$，C 端：

```c
float zf = z * s_gate;
h_new = clamp_q((int)lrintf((1.0f - zf) * (float)n * n_scale + zf * (float)h));
```

#### 为什么所有组共享 s_g

- 每组输出要 concat 成 256 维送解码器；
- 如果每组 scale 不同，concat 前还要逐组 requant；
- 共享 `s_g` 后，concat 就是直接拼接，零成本。

### 6.9 深度滤波的量化

DF 系数头的输出是 `df_scale` 域的 int8：

```
cr = coef_q * df_scale
ci = coef_q * df_scale
```

深度滤波本身在 **float 域**做（复数乘加），因为：

- 系数只有 960 个/帧，计算量小；
- 复数乘加用 int8 表示会引入额外误差；
- 输出要送 iSTFT，float 更自然。

所以 C 端在深度滤波前把 int8 系数反量化成 float，滤波后再写 float 谱。

### 6.10 量化误差来源汇总

| 来源 | 典型影响 | 缓解 |
|---|---|---|
| 权重量化 | 小 | QAT + per-tensor scale 校准 |
| 激活量化 | 中 | 校准 + QAT |
| LUT 输出量化 | 小 | 合理设置 `s_out` |
| GRU 递推累积 | 中 | 共享 `s_g`、QAT |
| 深度滤波反量化 | 很小 | 保持 float 滤波 |
| STFT/ERB 浮点 | 无 | 与训练端逐位一致 |

本工程实测：QAT vs 浮点仅 **-0.28 dB**；C vs Python int8 参考 **97.9–104.0 dB**（16-bit 输出下最大差 1 个 LSB）。

---

## 7. 量化参数总表

这些参数全部写在参数包头或各层记录里，C 端只读不算。

| 名称 | 含义 | 来源 | 本次实际值 |
|---|---|---|---|
| `norm_mean` | ERB log 均值 | 训练集统计 | -3.8175607 |
| `norm_std` | ERB log 标准差 | 训练集统计 | 4.5098953 |
| `in_scale` | 输入特征 int8 scale | 校准 | 0.0140734 |
| `s_q`（每层） | 卷积激活前 scale | 校准 | 逐层不同 |
| `s_out`（每层） | 卷积/激活后 scale | 校准 | 逐层不同 |
| `sw`（每层） | 权重 per-tensor scale | 权重统计 | 逐层不同 |
| `s_g` | GRU 共享激活 scale | 校准 | 0.1404129 |
| `s_zr` | GRU zr 线性输出 scale | 校准 | 每单元不同 |
| `s_gate` | sigmoid 输出 scale | 校准 | 每单元不同 |
| `s_npre` | GRU n 线性输出 scale | 校准 | 每单元不同 |
| `s_n` | tanh 输出 scale | 校准 | 每单元不同 |
| `mask_scale` | mask_erb 输出 scale | 校准 | 0.0078739 |
| `df_scale` | DF 系数输出 scale | 校准 | 0.0099649 |
| `erb_eps` | ERB log 保护项 | 固定 | 1e-5 |

**C 端派生量**（不写文件，init 时计算）：

| 名称 | 公式 |
|---|---|
| `mult`（conv） | `sw * s_in / s_q` |
| `mult`（linear） | `sw * s_in / s_out` |
| `mult_zr` | `sw_zr * s_g / s_zr` |
| `mult_n` | `sw_n * s_g / s_npre` |
| `n_scale` | `s_n / s_g` |
| 编码器→GRU requant | `conv[2].s_out / s_g` |

---

## 8. 参数包 v2 逐字节格式

文件：`work/run_dfn/dfn_int8.bin`（本次 944,280 字节，约 922 KB）。
全部小端序。

### 8.1 文件头（80 字节）

| 偏移 | 类型 | 字段 | 说明 |
|---|---|---|---|
| 0 | uint32 | `magic` | `0x324E4644`，ASCII `'DFN2'` |
| 4 | int32 | `version` | `2` |
| 8 | int32×12 | `hdr` | 见下表 |
| 56 | float×6 | `fs` | 见下表 |

`hdr[12]`：

| 下标 | 字段 | 本次值 |
|---|---|---|
| 0 | `n_conv` | 7 |
| 1 | `n_gru` | 4（2 层 × 2 组） |
| 2 | `groups` | 2 |
| 3 | `hidden` | 128 |
| 4 | `bands` | 32 |
| 5 | `df_order` | 5 |
| 6 | `df_bins` | 96 |
| 7 | `n_fft` | 512 |
| 8 | `hop` | 160（10 ms） |
| 9 | `n_freq` | 257 |
| 10 | `max_frames` | `1 + max_samples/hop`（仅作记录，流式 C 端不使用） |
| 11 | `n_lut` | 15（7 卷积 + 8 GRU 激活） |

`fs[6]`：

```
[0] norm_mean
[1] norm_std
[2] in_scale
[3] mask_scale
[4] df_scale
[5] erb_eps
```

**注意**：`max_frames` 只是导出时写入的建议值。流式 C 端按固定 `block_frames`（默认 32 帧 = 320 ms）分块推理，内存池与音频长度无关，因此该字段仅用于记录训练时的裁剪长度。

### 8.2 ERB 矩阵（32,896 + 1,028 字节）

```
M[bands][n_freq]   float32   32×257×4 = 32,896 B
col[n_freq]        float32   257×4 = 1,028 B
```

`M` 按行优先：`M[e*F + f]`。

### 8.3 LUT（每个 268 字节）

```
int32 act_type     # 0=identity, 1=elu, 2=relu, 3=sigmoid, 4=tanh
float s_in
float s_out
int8  table[256]
```

15 张表 = 15 × 268 = 4,020 字节（约 4 KB）。

### 8.4 卷积记录（每条 56 字节头 + 权重 + 偏置）

```
int32 cout, cin, kh, kw
int32 pad_h, pad_w
int32 stride_h, stride_w
int32 up            # 1=频率方向先上采样 2 倍
int32 act_lut       # LUT 编号
float sw, s_in, s_q, s_out
int8  w[cout*cin*kh*kw]
int32 bias[cout]
```

7 条记录：

| # | 层 | cin→cout | k | stride | up |
|---|---|---|---|---|---|
| 0 | enc0 | 1→32 | 3×3 | 2×1 | 0 |
| 1 | enc1 | 32→64 | 3×3 | 2×1 | 0 |
| 2 | enc2 | 64→128 | 3×3 | 2×1 | 0 |
| 3 | dec0 | 64→64 | 3×3 | 1×1 | 1 |
| 4 | dec1 | 64→32 | 3×3 | 1×1 | 1 |
| 5 | dec2 | 32→32 | 3×3 | 1×1 | 1 |
| 6 | mask | 32→1 | 1×1 | 1×1 | 0 |

### 8.5 GRU 记录（每条 44 字节头 + 权重 + 偏置）

```
int32 cin, hidden, lut_sig, lut_tanh
float sw_zr, sw_n, s_g, s_zr, s_gate, s_npre, s_n
int8  wzr[2*hidden * (cin+hidden)]
int32 bzr[2*hidden]
int8  wn[hidden * (cin+hidden)]
int32 bn[hidden]
```

顺序：层 0 组 0、层 0 组 1、层 1 组 0、层 1 组 1。

### 8.6 DF 线性记录

```
int32 cout, cin
float sw, s_in, s_out
int8  w[cout*cin]
int32 bias[cout]
```

本次：$cout=960,\ cin=256$，权重 245,760 字节。

### 8.7 读取顺序（C 端 `audio_ainr_init`）

```
头 → ERB M → ERB col → LUT×15 → Conv×7 → GRU×4 → DF
```

`audio_ainr_get_size` 用同样的顺序只读 + `fseek` 测量，不写内存。两边顺序必须严格一致。

---

## 9. C 端怎么用

### 9.1 编译

```powershell
cd d:\learning\音频事件检测\c
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

MSVC 编译，输出 `c\build\audio_denoise.exe`。

### 9.2 运行

```powershell
.\c\build\audio_denoise.exe .\c\model\model_int8.bin noisy.wav out.wav
```

- 输入必须是 **16 kHz 单声道 PCM16**；
- 输出同采样率、同长度。

### 9.3 流式 API（逐 10 ms）

```c
AudioApiConfig cfg = { model_path, max_samples, 0, 1, 0 };
/* block_frames=0 → 默认 32 帧/块；ainr_flag=1 开降噪；agc_flag=0 关 AGC */
audio_api_get_size(&cfg, &pool_bytes);       // 1) 问需要多少内存
pool = malloc(pool_bytes);                   // 2) 自己分配（16 字节对齐）
audio_api_init(&api, pool, pool_bytes, &cfg); // 3) 加载模型
const int hop = audio_api_hop(api);          // 4) 一拍 = 10 ms = 160 点
int fed = 0, written = 0;
while (fed < n_samples) {                    // 5) 逐拍送入，产出追加到输出
    int n = (n_samples - fed < hop) ? n_samples - fed : hop;
    const int produced = audio_api_apply(api, in + fed, n, out + written);
    fed += n;
    written += produced;                     //    预热阶段 produced 可能为 0
}
int produced = 0;
do {                                         // 6) 排空尾部
    produced = audio_api_flush(api, out + written, n_samples - written);
    if (produced > 0) written += produced;
} while (produced > 0);                      //    完成后 written == n_samples
audio_api_deinit(api);                       // 7) 清理
free(pool);                                  // 8) 释放整池
```

`audio_api_apply` 返回**本次实际产出**的样本数：启动阶段为 0（反射 + 分块前视），
稳定后每次进 `hop` 出 `hop`。输入送完必须用 `audio_api_flush` 排空尾部反射与
尚未合成完的帧，最终产出总数等于输入总数。

配置共五个字段：

| 字段 | 含义 |
|---|---|
| `model_path` | int8 参数包路径 |
| `max_samples` | 配置合法性字段（要求为正），不参与容量计算 |
| `block_frames` | 每块帧数，0 表示默认 32 帧（10 ms/帧 → 320 ms/块） |
| `ainr_flag` | 1：启用 int8 降噪；0：旁路，输入谱直接送合成 |
| `agc_flag` | 1：启用 AGC 自动增益；0：关闭 |

**为什么用内存池**：嵌入式/实时场景不能在运行期 `malloc`。所有内存在 init 时一次性切分，process 阶段零分配、零碎片。

**为什么内存池大小与音频长度无关**：`get_size` 只依赖模型维度与 `block_frames`。STFT 用固定长度的环形缓冲与首尾反射缓冲，输入谱环只保留编码器需要的 `N + 12` 帧，输出谱环只保留一个块的 `N + 6` 帧。因此 10 秒和 10 分钟的音频用同一块池（约 1.25 MB），`max_samples` 不参与任何容量计算。

### 9.4 参数保护与错误码

所有对外函数都先做 `*_args_check`：

- 空指针；
- `max_samples > 0`；
- `block_frames == 0` 或 $\ge 2\,halo$（12 帧）；
- 池 16 字节对齐；
- 池大小 >= 规划值；
- 单拍样本数 `n_samples` 在 `(0, hop]`；
- 模型维度与 STFT/common 一致（`n_freq`、`hop`）；
- init 结束自检：`audio_arena_used == plan.total_bytes`，防止分配顺序与规划漂移。

任何一项不满足都返回错误码，不会越界写。错误码按模块分段定义在 `c/src/common/audio_error.h`，每段 1000 个编号：

| 模块 | 基址 | 错误码 |
|---|---:|---|
| FFT/STFT | -1000 | `AUDIO_FFT_ERROR_PARAM` -1001、`_STATE` -1002、`_CAPACITY` -1003、`_MEM` -1004 |
| AINR | -2000 | `AUDIO_AINR_ERROR_PARAM` -2001、`_IO` -2002、`_FORMAT` -2003、`_MEM` -2004 |
| AGC | -3000 | `AUDIO_AGC_ERROR_PARAM` -3001 |
| common | -4000 | `AUDIO_COMMON_ERROR_PARAM` -4001、`_MEM` -4002 |
| WAV | -5000 | `AUDIO_WAV_ERROR_PARAM` -5001、`_IO` -5002、`_FORMAT` -5003、`_MEM` -5004、`_UNSUPPORTED` -5005 |
| CLI 应用层 | -6000 | `AUDIO_APP_ERROR_PARAM` -6001、`_STATE` -6002、`_MEM` -6003、`_UNSUPPORTED` -6004 |
| 统一 API | -10000 | `AUDIO_API_ERROR_PARAM` -10001、`_MEM` -10002 |

**跨模块叠加**：内层错误码上抛到 API 时，API 用 `AUDIO_API_ERROR_BASE + 内层错误码` 作为对外返回值。例如模型文件打不开：AINR 返回 `-2002`，API 返回 `-12002`（-10000 + -2002）；`audio_error_str(-12002)` 打印 `api: ainr stage failed`，数字部分保留原始码便于定位。

约定：状态型函数返回 `AUDIO_OK` / 负错误码；返回产出样本数的函数用 `>= 0` 表示数量、负数为错误码；模块内部错误码同段内原样上抛，跨模块由上层叠加一次，不重复包装。`audio_error_str()` 负责把错误码转成可读文本（CLI 打印用）。

---

## 10. C 代码逐文件讲解

> 代码风格：统一前缀 `audio_` + 模块名。所有模块遵循 `get_size → get_scratch_size → init → apply → deinit`；
> 返回值统一用 `c/src/common/audio_error.h` 的分段错误码（各模块 `AUDIO_<模块>_ERROR_*`，跨模块由 API 叠加），不再出现裸 `-1`。

#### 全局错误码 `src/common/audio_error.h/.c`

**职责**：只提供错误码字典与文本转换，不参与算法。

分段规则见 9.4：每个模块 `AUDIO_<模块>_ERROR_*` 占 1000 个编号，API 对外返回 `-10000 + 内层码`。`audio_error_str(code)` 把错误码转成常量字符串，CLI 打印用（如 `process failed: api: ainr stage failed (code -12002)`）。模块本身不打印错误码，只负责本段内原样上抛，跨模块由上层叠加一次，保证同一错误在调用栈里不丢失来源。

### 10.1 `src/common/audio_mem.h/.c`

**职责**：一个极简的线性内存池（arena），只分配、不释放。

| 函数 | 作用 |
|---|---|
| `audio_mem_align_up(value, align)` | 向上对齐，`(v + align-1) & ~(align-1)` |
| `audio_arena_init(a, mem, size)` | 记录起始地址、大小、已用 0 |
| `audio_arena_alloc(a, bytes)` | 先对齐，再切一块，返回指针；越界返回 NULL |
| `audio_arena_used(a)` | 已用字节数（含对齐填充） |
| `audio_arena_remaining(a)` | 剩余字节数 |
| `audio_arena_reset(a)` | 已用归零（不擦数据） |

**为什么对齐**：float/int32 在 4 字节边界；SIMD 或缓存行通常 16 字节。`AUDIO_MEM_ALIGN=16` 保证后续指针可直接强转。

**关键点**：`audio_arena_alloc` 每次先对齐再加字节，因此“规划”和“实际分配”必须用同一套 `add_alloc` 公式，否则会差几个字节。工程的 `audio_api_plan_build` 和 `audio_ainr_get_size` 都严格遵守这一点，并在 init 末尾用 `audio_arena_used == plan.total_bytes` 自检。

### 10.2 `src/common/audio_wav_io.h/.c`

**职责**：读写 16-bit PCM WAV，不依赖第三方库。

| 函数 | 作用 |
|---|---|
| `read_u16/read_u32` | 小端读 2/4 字节 |
| `audio_wav_read_mono16` | 解析 RIFF/WAVE，找到 `fmt ` 和 `data`，读 PCM16，转 float |
| `audio_wav_write_mono16` | 写 44 字节标准头 + PCM16 数据 |

**读取流程**：

1. 读 `RIFF`、文件大小、`WAVE`；
2. 循环读 chunk：`fmt ` 记录声道数/采样率/位深，`data` 记录数据区；
3. 只接受 `channels==1`、`bits==16`；
4. 每个采样 `int16 / 32768.0` 转 float。

**写入流程**：

1. 写 `RIFF` + 文件长度；
2. 写 `fmt `（PCM=1，单声道，16 kHz，16 bit）；
3. 写 `data`；
4. 每个 float 先 `clamp(-1,1)`，再 `lrintf(x * 32767)` 转 int16。

**为什么除 32768、乘 32767**：int16 范围是 `[-32768, 32767]`，除以 32768 保证 `-32768 → -1.0`；写出时乘 32767 防止 `+1.0` 溢出到 32768。

### 10.3 `src/fft/audio_fft_core.h/.c`

**职责**：迭代式 radix-2 复数 FFT。

| 函数 | 作用 |
|---|---|
| `audio_fft_radix2(re, im, n, inverse)` | 原地 FFT；`inverse=1` 时做 IFFT |

**实现步骤**：

1. **位反转置换**：把下标按二进制倒序重排；
2. **蝶形运算**：$len=2,4,8,\dots,n$，每级用旋转因子 $w=\exp(-2\pi i/len)$；
3. **逆变换**：用 $\exp(+2\pi i/len)$，最后整体除以 `n`。

**为什么用查表旋转因子**：`cos/sin` 只算一次，后面复用；C 端每次 STFT 要跑 126 帧 × 512 点 FFT，查表能省大量时间。

### 10.4 `src/fft/audio_fft_stft.h/.c`

**职责**：流式 STFT/iSTFT，与离线 `torch.stft(center=True, pad_mode='reflect')` 逐帧等价。

| 函数 | 作用 |
|---|---|
| `audio_stft_get_size` | 常驻内存：`sizeof(AudioStft) + 5*n_fft + 2*(pad+1)`（窗、输入环、OLA、窗能量、输出暂存、首尾反射缓冲） |
| `audio_stft_get_scratch_size` | 临时区：`re[n_fft] + im[n_fft]` |
| `audio_stft_init` | 分配环形缓冲、首尾反射缓冲并生成周期 hann 窗 |
| `audio_stft_reset` | 清空环形缓冲、反射缓冲与计数，复用于下一段音频 |
| `audio_fft_apply` | FFT 模块入口：送入一段（典型一 hop）样本，凑满一帧就分析并写谱环 |
| `audio_fft_flush` | 送入尾部反射并把 `input_done` 置 1 |
| `audio_ifft_apply` | iFFT 模块入口：有降噪谱就合成一帧并拷出；全部合成完后补齐尾部样本 |
| `audio_stft_analyze` | 喂入 n 个样本，凑满一帧就做一次 STFT 写入 `common` 谱环 |
| `audio_stft_synthesize_frame` | 用一帧降噪谱做 IFFT+OLA，写完一个 hop 的 OLA 后输出新样本 |

#### 为什么是“流式”：反射填充靠缓存 + 喂入顺序实现

离线 `center=True` 相当于两端各反射补 $pad = n_{fft}/2$ 点。流式版本不做整段拷贝，靠两块小缓冲（各 `pad+1` 点）还原同样的样本序列：

1. 首部反射：前 `pad+1` 个样本先存进 `head_buf`；凑满后按 `in[pad], in[pad-1], ..., in[1]`（倒序）送出，随后送出 `in[0..pad]`；
2. 正式信号：之后每来一个样本就直接送给分析；
3. 尾部反射：`tail_ring` 始终保存最近 `pad+1` 个样本，`audio_fft_flush` 时按 `in[n-2], in[n-3], ..., in[n-pad-1]`（倒序）送出。

三段时间轴拼起来正好等于离线的 `padded` 序列，所以第 t 帧的窗内容与离线完全相同，帧号也一一对应。因为要等 `pad+1` 个样本才能开始，流式处理天然有半窗（16 ms）前视。

#### 分析 `audio_stft_analyze`

1. 把新样本写进长度 `n_fft` 的**环形缓冲** `inring`；
2. 每当累计喂入样本数达到 `(t+1)*hop`，就取环形缓冲中最新 `n_fft` 点 → 乘 hann 窗 → FFT → 写 `spec_re/im`；
3. 同时推进 `frame_idx`，并把 `spec_count` 加一（环形谱缓冲由 `common` 管理）。

取窗时按 $head = (write\_pos - n_{fft}) \bmod n_{fft}$ 展开成连续拷贝，避免两段 memcpy 的边界错误。

#### 合成 `audio_stft_synthesize_frame`

1. 对降噪后的一帧做 IFFT，乘 hann 窗；
2. 加进长度 `n_fft` 的 `ola` 缓冲；
3. 同时累加窗平方和 `env`；
4. 一段 OLA 满 `hop` 点时，用 `acc/env` 归一化并写入 `out_buf`，前导 `pad` 点（对应离线被裁掉的左侧）只清槽位不输出；
5. `audio_ifft_apply` 在全部帧合成完后调用内部尾部补齐，把最后一帧 OLA 内尚未输出的样本写满，保证总样本数 = 输入样本数。

流式 OLA 的好处是：任一时刻只有 `n_fft` 个样本的叠加状态，不需要 $T \times n_{fft}$ 的整段缓冲。

### 10.5 `src/common/audio_common.h/.c`

**职责**：跨模块共享的会话参数 + 两个**定长谱环**。

```c
#define AUDIO_STREAM_HALO 6           /* 编解码器合计时域上下文半径（帧） */
#define AUDIO_STREAM_HIST 6           /* GRU 跨块保留的 g 帧数 */
#define AUDIO_STREAM_BLOCK_DEFAULT 32 /* 默认每块产出帧数 */

typedef struct {
    int n_fft, hop, n_freq;
    int block_frames;   /* N */
    int enc_width;      /* N + 2*halo：输入谱环容量 */
    int dec_width;      /* N + halo  ：解码侧需要的帧数 */
    int max_samples;    /* 仅校验 */

    long long spec_head;       /* 谱环中最早帧的绝对帧号 */
    int spec_count;            /* 谱环有效帧数 */
    long long frames_produced; /* STFT 已产出帧总数（= T） */
    int out_count;             /* 输出谱环待合成帧数 */

    float *spec_re, *spec_im;  /* 输入谱环 [enc_width][n_freq] */
    float *out_re, *out_im;    /* 输出谱环 [block_frames][n_freq] */
} AudioCommon;
```

| 函数 | 作用 |
|---|---|
| `audio_common_get_size` | 两个谱环（$enc\_width + block\_frames$ 帧 × $n_{freq}$ × 2 通道 float） |
| `audio_common_init` | 从池分配谱环，填会话参数 |
| `audio_common_reset` | 复位帧号与计数，保留内存 |
| `audio_common_deinit` | 清空指针（不 free） |

**为什么需要“环”而不是整段谱**：模型每次只处理一个块，块需要 $[s-halo,\ s+N+halo)$ 这一段谱。于是输入谱只保留最近 $N + 2\,halo$ 帧，旧帧被覆盖；输出也只需要暂存一个块的 `N` 帧等 iSTFT 消费。容量因此只由 `block_frames` 决定。

**绝对帧号**：`spec_head + spec_count - 1` 是当前最新帧号，模型按 `s` 定位每块在环中的偏移，因此所有帧号都不需要取模运算，也不会与音频长度耦合。

### 10.6 `src/ainr/audio_ainr_nn.h/.c`

**职责**：三个 int8 算子，不含任何内存分配。

#### `audio_ainr_conv2d_i8`

签名：

```c
void audio_ainr_conv2d_i8(const int8_t *x, int H, int W,
                          const AudioAinrConv *L, int8_t *y);
```

计算输出尺寸：

```c
int hin = L->up ? H * 2 : H;
int Hout = (hin + 2*pad_h - kh) / stride_h + 1;
int Wout = (W + 2*pad_w - kw) / stride_w + 1;
```

四重循环（输出通道 → 输入通道 → 核高 → 核宽）：

```c
for (co...) {
  for (oh...) {
    for (ow...) {
      int32_t acc = L->bias[co];
      for (ci...) {
        for (i = 0; i < kh; ++i) {
          int ih = oh*sh - pad_h + i;
          if (ih < 0 || ih >= hin) continue;
          for (j = 0; j < kw; ++j) {
            int iw = ow*sw - pad_w + j;
            if (iw < 0 || iw >= W) continue;
            int8_t xv = x[(ci*H + (L->up ? (ih >> 1) : ih))*W + iw];
            acc += (int32_t)L->w[((co*L->cin + ci)*kh + i)*kw + j] * xv;
          }
        }
      }
      int q = clamp_q(lrintf((float)acc * L->mult));
      y[(co*Hout + oh)*Wout + ow] = L->lut[q + 128];
    }
  }
}
```

**逐点解释**：

- `up`：频率方向先最近邻放大 2 倍，所以读取输入时用 `ih >> 1`（整数除 2），不额外占内存；
- 越界直接跳过，等价于零填充（zero padding）；
- `acc` 用 int32 累加，int8×int8 最多 127×127≈1.6e4，乘以核大小仍远小于 2^31；
- $mult = sw \cdot s_{in}/s_q$，把累加值换算到激活前的 int8；
- `lut[q+128]` 完成“激活 + 输出量化”一步到位。

**边界处理**：`ih` 是 padding 后的坐标，$ih < 0$ 或 $\ge hin$ 就是补零区域。这里没有显式写零缓冲，而是直接跳过，省内存也省时间。

#### `audio_ainr_linear_i8`

```c
for (co) {
  int32_t acc = bias[co];
  for (ci) acc += w[co*cin + ci] * x[ci];
  q = clamp_q(lrintf(acc * mult));
  y[co] = clamp_q(q);   // identity 激活：直接饱和
}
```

**为什么没有 LUT**：DF 头是 identity 激活，输出就是量化值本身，只需 clamp。$mult = sw \cdot s_{in}/s_{out}$。

#### `audio_ainr_gru_cell`

```c
void audio_ainr_gru_cell(x, h, G, zbuf, rbuf, rh, n, cat)
```

内部步骤：

1. **拼 cat**：$cat=[x,h]$；
2. **zr 线性**：$acc = b_{zr} + \sum w_{zr}\,cat$，乘 `mult_zr` 得 `q_zr`；
3. **sigmoid LUT**：前 128 个是 z，后 128 个是 r，都查 `lut_sig`；
4. **rh**：$rh = \operatorname{clamp}(\operatorname{round}(r \cdot h \cdot s_{gate}))$；
5. **重拼 cat**：$cat=[x,rh]$；
6. **n 线性**：$acc = b_n + \sum w_n\,cat$，乘 `mult_n` 得 `q_npre`；
7. **tanh LUT**：$n = lut_{tanh}[q_{npre}+128]$；
8. **hidden 更新**：$h = \operatorname{clamp}(\operatorname{round}((1-z\,s_{gate})\,n\,n_{scale} + z\,s_{gate}\,h))$。

**原地更新**：`h` 指针直接写回，调用方传的是 `hstate` 中该组该层的地址。

**临时区复用**：`zbuf/rbuf/rh/n/cat` 由调用方提供，四个单元共享同一组，因为 GRU 是串行执行。

### 10.7 `src/ainr/audio_ainr_model.h/.c`

**职责**：参数包扫描/加载、scratch 布局、分块前向。

#### 数据结构

```c
typedef struct {
    int n_conv, n_gru, groups, hidden, bands, df_order, df_bins;
    int n_fft, hop, n_freq;
    float norm_mean, norm_std;
    float in_scale, mask_scale, df_scale, erb_eps, s_g;
    float *erb_M, *erb_col;
    int n_lut; int8_t *luts;
    AudioAinrConv *conv;   /* [n_conv] */
    AudioAinrGRU  *gru;    /* [n_gru]  */
    AudioAinrLinear df;
    AudioDfnDims dims;
    int8_t *hstate;       /* [n_layers][groups][hidden] GRU 隐状态 */
    int8_t *ghist;        /* [AUDIO_STREAM_HIST][groups*hidden] g 历史环 */
    long long gru_next;   /* 下一个待处理的绝对帧号 */
} AudioAinrModel;
```

`AudioAinrMeta` 是给 API 层做规划的轻量快照：维度 + `dims` + 常驻字节数，不含指针。

**三个流式状态的含义**：

- `hstate`：分组 GRU 的隐状态，跨块保留，新块直接从上一块的状态继续；
- `ghist`：最近 6 帧的 GRU 输出（`g`），解码器需要 `[s-3, s+N+2]` 这段 `g`，靠它补齐块左侧历史；
- `gru_next`：GRU 已经算到哪一帧。相邻块的 `g` 区间有重叠，用它保证每帧只递推一次。

#### `read_head`

读 80 字节头，校验：

- magic/version；
- 各维度 > 0；
- `n_freq == n_fft/2 + 1`；
- `n_gru % groups == 0`；
- `df_bins <= n_freq`；
- 所有 scale > 0。

#### `read_conv_meta`

读 56 字节卷积头，拆成 `ConvMeta`，校验尺寸/stride/scale。

#### `scan_measure`

**不写内存**，只做三件事：

1. 按 init 顺序累加常驻内存（结构体数组、ERB、LUT、权重、偏置）；
2. 用 `fseek` 跳过数据区；
3. 推导 `AudioDfnDims`（编码器/解码器通道与频率、`cmax`、mask 频率等），并调用 `scratch_layout` 算 scratch。

**维度推导**：

- 第 0 层输入频率 = `bands`；
- 第 1/2 层输入 = 上一层输出；
- 第 3 层（dec0）输入 = `enc_f[2]`；
- 第 4/5 层输入 = 上一层输出；
- 第 6 层（mask）输入 = `dec_f[2]`。

输出频率用：

```c
out_dim(in, k, pad, stride) = (in + 2*pad - k) / stride + 1
```

#### `scratch_layout`

用宏 `ALLOC(field, bytes)` 依次切分；`base==NULL` 时只算大小，`base!=NULL` 时写指针。这样 `get_size` 和 `audio_ainr_get_scratch_size` 共用同一份布局，不会漂移。

宽度只有两个：$EW = N + 2\,halo = N + 12$（编码器侧），$DW = N + halo = N + 6$（解码器侧）。

| 缓冲区 | 大小（字节） | 用途 |
|---|---|---|
| `f0` | `bands*EW` | ERB int8 特征 |
| `f1` | `enc_ch0*enc_f0*EW` | enc0 输出 |
| `f2` | `enc_ch1*enc_f1*EW` | enc1 输出 |
| `f3` | `enc_ch2*enc_f2*EW` | enc2 输出（requant 后送 GRU） |
| `dec0` | `groups*hidden*DW` | GRU 输出 reshape + 左侧 3 帧历史 |
| `dec1` | `dec_ch0*dec_f0*DW` | dec0 输出 |
| `dec2` | `dec_ch1*dec_f1*DW` | dec1 输出 |
| `dec3` | `dec_ch2*dec_f2*DW` | dec2 输出 |
| `mask` | `mask_f*DW` | mask_erb（一个块） |
| `mask_lin` | `n_freq*4` | 当前帧线性频点 mask（float） |
| `xin` | `groups*cmax` | 当前帧各组输入 |
| `zbuf/rbuf/rhbuf/nbuf` | `hidden` 各 | GRU 临时 |
| `cat` | `cmax+hidden` | `[x,h]` 拼接 |
| `dfx` | `groups*hidden` | DF 头输入（一帧） |
| `dfy` | `df_cout` | DF 头输出（一帧） |

注意与旧版的区别：`hstate`/`ghist` 属于模型的**常驻**内存（init 时分配），DF 系数也不再整块缓存 `dfc[df_cout][N]`，而是逐帧算、逐帧用，所以 scratch 里没有它们。

#### `audio_ainr_get_size`

1. 参数校验；
2. 打开文件、`read_head`；
3. `scan_measure` 统计常驻内存（含 `hstate`、`ghist`）并推导 `dims`；
4. 输出 `meta`（维度、`bytes`）。

这里不再需要 `max_samples`：常驻内存与音频长度无关。

#### `audio_ainr_get_scratch_size`

`scratch_layout(dims, block_frames, NULL, &s)`，只返回字节数。

#### `audio_ainr_init`

1. 参数校验；
2. 重新读头；
3. 从 arena 分配：`conv[n_conv]` → `gru[n_gru]` → ERB M → col → LUT → 各层权重/偏置 → `hstate` → `ghist`；
4. 每个 LUT 读 268 字节，`lut[i]` 指向表体；
5. 每个 conv：读头 → 分配 `w/bias` → 读数据 → 计算 $mult = sw \cdot s_{in}/s_q$；
6. 每个 GRU：读头 → 分配 `wzr/bzr/wn/bn` → 读数据 → 计算 `mult_zr/mult_n/n_scale`；
7. DF：读头 → 分配 `w/bias` → 读数据 → 计算 `mult`；
8. 校验 `fread` 全部成功。

**注意**：init 的分配顺序必须与 `scan_measure` 完全一致，否则 `audio_arena_used != audio_ainr_get_size` 累加结果会不一致。

#### `audio_ainr_reset`

每段音频开始前调用：`gru_next = 0`，`hstate`、`ghist` 全部清零。

#### `audio_ainr_apply`（单块，6 步）

设块起点为绝对帧号 $s = next\_block$（模型内部维护），$T$ 为整段总帧数，$N = block\_frames$，$n_{out}=\min(N,T-s)$。

**第 1 步：ERB 特征（EW 帧）**

```c
for j in [0, EW):
  fr = s - 6 + j;
  if (fr < 0 || fr >= T) { f0[:, j] = 0; continue; }   // 越界帧补零
  slot = fr % EW;                                      // 谱环槽位
  feat[e] = (log(Σ_f M[e*F+f]*|X[slot][f]| + eps) - mean) / std
  f0[e][j] = clamp(feat[e] / in_scale)
```

**第 2 步：编码器 + 逐层零填充**

```c
conv2d(f0,  bands,  EW, conv[0], f1);  zero_oob_cols(f1, ...);
conv2d(f1,  enc_f0, EW, conv[1], f2);  zero_oob_cols(f2, ...);
conv2d(f2,  enc_f1, EW, conv[2], f3);
rq = conv[2].s_out / s_g;  f3 *= rq 并 clamp;
```

`zero_oob_cols(buf, chan, width, frame0, T)` 把绝对帧号为负或 $\ge T$ 的列清零。这一步是流式正确性的关键：

- PyTorch 的卷积是**每层各自**在特征图外侧补零；
- 流式只算一个窗口，窗口外的“帧”如果保留上一层算出的非零值，就不再等价于补零；
- 所以每层卷积后都要把越界列重新清零，否则流首/流尾的偏差会通过 GRU 状态扩散到全程。

`frame0` 的取法：编码器三层用 `s - halo`，解码器用 `s - 3`（解码侧只需要左侧 3 帧）。

**第 3 步：分组 GRU（逐帧递推）**

1. 先把 `dec0` 左侧历史段 `[s-3, gru_next)` 从 `ghist` 拷进缓冲，其余部分清零；
2. 对 `fr` 从 `gru_next` 到 `min(s+N+2, T-1)` 逐帧：
   - 从 `f3` 的 `[128][4]` 按组 gather 出 `xin[g]`；
   - 每层每组调 `gru_cell`，`hstate` 原地更新；
   - 最后一层输出写进 `dec0` 的第 `fr-(s-3)` 列，同时写进 `ghist[fr % 6]`；
3. $gru\_next = s + N + 3$。

因为块之间 `g` 区间重叠 3 帧，用 `gru_next` 保证每帧只算一次，且历史值一致。

**第 4 步：解码器 + mask 头**

```c
conv2d(dec0, enc_f2, DW, conv[3], dec1); zero_oob_cols(dec1, ...);
conv2d(dec1, dec_f0, DW, conv[4], dec2); zero_oob_cols(dec2, ...);
conv2d(dec2, dec_f1, DW, conv[5], dec3);
conv2d(dec3, dec_f2, DW, conv[6], mask);
```

**第 5 步：逐输出帧的前处理**

对 $k \in [0, n_{out})$，帧 $t=s+k$，解码缓冲索引 $i=k+3$：

```c
mask_lin[f] = Σ_e M[e*F+f]*(mask[e][i]*mask_scale) / max(col[f], 1e-8)
dfx = dec0[:, i];  linear_i8(dfx, &df, dfy)   // DF 系数：一帧 960 个
```

**第 6 步：深度滤波 / 高频 mask**

```c
for b in [0, 257):
  if (b < df_bins)                       // 低频：复数滤波，跨帧取 t-q
    yr = Σ_q (wr*Xr[ti] - wi*Xi[ti]),  yi = Σ_q (wr*Xi[ti] + wi*Xr[ti])
    ti = t - q, q in [0,5)，ti<0 时跳过
  else                                   // 高频：实数 mask
    yr = mask_lin[b]*spec_re[t][b], yi = mask_lin[b]*spec_im[t][b]
out_re[k][b] = yr;  out_im[k][b] = yi
out_im[k][0] = 0;  out_im[k][256] = 0   // DC 与 Nyquist 虚部置 0
```

与离线版相比，DF 系数不再按 `[cout][T]` 存整段，而是每帧现算一次（960 个 int8 乘加），换来整块 `df_cout*N` 的常量级节省，且结果完全相同（DF 头是逐帧独立的线性层）。

#### `audio_ainr_bypass`（关闭降噪时）

模块不再接收开关参数：`ainr_flag=0` 时由 API 层改调 `audio_ainr_bypass`。它复用同一套块推进条件（`ainr_block_ready`），只把输入谱按帧拷到输出谱环并令 VAD=1，使 iSTFT/AGC 仍按同样的节奏工作。

### 10.8 `src/api/audio_api.h/.c`

**职责**：对外唯一入口，负责参数校验、内存规划、模块编排。

#### 内部结构

```c
struct AudioApi {
    AudioCommon common_module;   /* 共享上下文：会话参数 + 输入/输出谱环 + VAD */
    AudioAinrModel ainr_module;  /* int8 模型（常驻参数、权重、GRU 状态） */
    AudioStft stft_module;       /* 流式 STFT/iSTFT 前端 */
    AudioAgc agc_module;         /* 自动增益控制（VAD 门控） */
    float *scratch;       /* 各模块共用临时区 */
    size_t scratch_bytes;
    size_t pool_bytes;
    int block_frames;     /* 每块帧数 N */
    int ainr_flag;        /* 1：启用降噪 */
    int agc_flag;         /* 1：启用 AGC */
};
```

#### 模块开关

`ainr_flag` / `agc_flag` 来自 `AudioApiConfig`，在 init 时存进句柄，`apply` 每拍读取并决定调用哪个模块入口（模块函数本身不再接收开关）：

| ainr | agc | 行为 |
|---|---|---|
| 1 | 0 | 纯降噪（默认，与离线参考一致） |
| 1 | 1 | 降噪 + AGC，AGC 用 AINR 的 VAD 门控 |
| 0 | 1 | 旁路降噪：输入谱直送合成，VAD 恒为 1，AGC 独立工作 |
| 0 | 0 | 纯 STFT/iSTFT 直通 |

#### 规划 `audio_api_plan_build`

1. `audio_ainr_get_size` → 模型常驻 + `meta`；
2. `audio_stft_get_size` → 窗 + 环形缓冲 + 首尾反射缓冲；
3. `audio_common_get_size` → 输入谱环 + 输出谱环；
4. 取 `max(stft_scratch, ainr_scratch)`；
5. 按 `句柄 → 模型 → STFT → common → scratch` 累加，得到 `total_bytes`。

**为什么取 max**：STFT 与模型不会同时使用 scratch，复用一块即可。

#### `audio_api_init`

1. 校验（含 16 字节对齐、池大小）；
2. `audio_arena_init`；
3. 依次分配/初始化：句柄 → 模型 → STFT → common → scratch；
4. 校验 `stft.n_freq == ainr.n_freq == common.n_freq` 且 `common.hop == ainr.hop`；
5. 自检 `arena_used == plan.total_bytes`。

#### `audio_api_apply`：逐 10 ms 一拍

调用方每次送入一个 hop（10 ms），`apply` 内部按四段流水线各推进一次，返回本次产出：

```c
/* 每拍调用一次；in 长度 n = 1..hop，out 至少 hop 个 float */
audio_fft_apply(st, c, scratch, in, n_samples);          // 1) 缓存拼帧 + 首尾反射
if (ainr_flag) audio_ainr_apply(&api->ainr_module, c, scratch);
else          audio_ainr_bypass(&api->ainr_module, c);    // 2) 够一块就降噪 / 或直通
int produced = audio_ifft_apply(st, c, scratch, out, hop); // 3) 合成一帧并拷出
if (agc_flag) audio_agc_apply(&api->agc_module, c, out, scratch); // 4) 增益
return produced;                                           //    预热阶段可为 0
```

`audio_api_flush` 负责收尾：

```c
audio_fft_flush(st, c, scratch);              // 1) 送尾部反射，置 input_done
while (!audio_api_drained(api)) {             // 2) 逐拍排空残余
    if (ainr_flag) audio_ainr_apply(&api->ainr_module, c, scratch);
    else          audio_ainr_bypass(&api->ainr_module, c);
    int produced = audio_ifft_apply(st, c, scratch, out, out_cap);
    if (agc_flag) audio_agc_apply(&api->agc_module, c, out, scratch);
    if (produced > 0) return produced;        // 3) 本次有产出就交给调用方
}
return 0;                                     // 4) 0 = 已排空
```

- `audio_fft_apply` 逐样本写入环形缓冲，凑满 `n_fft` 点就产出一帧；前 `pad+1` 个样本先缓存，凑满后自动补首部反射；
- `audio_ainr_apply` 每次至多处理一块：必须等块尾上下文（`s + N + halo`）齐全，且上一块输出谱已合成完，才覆盖输出谱环；
- `audio_ifft_apply` 每次合成一帧，把新样本写进 `out_buf` 后拷到调用方缓冲，并把区间 `[0, produced)` 登记给 AGC；
- `audio_agc_apply` 消费该区间，长度为 0 时直接跳过；
- 两个模块开关都在 API 层判断：`ainr_flag=0` 时调用 `audio_ainr_bypass`（输入谱按帧拷到输出谱、VAD=1），`agc_flag=0` 时干脆不调用 AGC；
- 谱环只保留 `N+12` 帧，`next_block` 单调前进，内存不随音频长度增长；
- 输出天然落后输入 `pad + 1 帧 + (N+HALO)` 帧，启动阶段 `apply` 返回 0 属正常。

**模块化**：API 层不含任何算法细节，帧数、归一化、STFT 参数都在模块内部从 `common`/模型读取。

### 10.9 `src/agc/audio_agc.h/.c`

**职责**：电平自动增益控制。输入是合成后的 `hop` 个样本与一个 VAD 标志，输出原地改写。

> 完整原理（公式推导、参数与时间常数、数值示例、设计取舍、调参建议）见
> **[AGC_原理详解.md](AGC_原理详解.md)**；本节只做与代码的对照速览。

**电平口径**：帧峰值（每拍 10 ms / 160 样本内 `max|x|`），目标 $-3$ dBFS。每帧：

1. 求帧峰值 `peak`，平滑成 `level_db`（上升系数 0.6、回落 0.1，避免单帧静音抬增益）；
2. VAD=1 且已有电平观测时，向目标增益收敛：衰减用 0.5、提升用 0.12（快压慢放）；VAD=0 时增益以 0.08/帧缓慢回落到 0 dB，避免抬高底噪；
3. 瞬时保护：$g \le -3 - 20\log_{10}(peak)$，保证本帧峰值乘增益不超过目标；
4. 帧内施加增益：需要衰减时立即用新增益（不削顶），需要提升时按样本线性爬升，最后硬限幅到 $[-1,1]$。

增益范围 $[-24, +30]$ dB，状态只有一个结构体，无动态缓冲。

**VAD 从哪来**：`audio_ainr_apply` 在算 ERB 特征时顺路统计每帧能量，对自适应噪声底做双时间常数跟踪（下降 0.5、上升 0.02），超过噪声底 6 dB 判为语音，并挂起 12 帧（120 ms）避免字间抖动；输出谱再复核一次——若该帧输出能量不足输入的 1/4，说明降噪把它判成噪声，VAD 改判 0。结果写进 `common->vad_frame[k]`（每帧）与 `common->vad`（最近一帧），AGC 直接消费。

### 10.10 `src/audio_main.c`

**职责**：CLI 示例，只做参数解析、WAV 读写、内存池申请。

| 函数 | 作用 |
|---|---|
| `print_usage` | 打印用法 |
| `alloc_aligned_pool` | `malloc(bytes+16)`，手动向上对齐到 16 字节，返回对齐指针和原始指针 |
| `main` | 读 WAV → get_size → 分配池 → init → 逐 hop apply → flush → 写 WAV → deinit → free |
| `process_and_write` | 按 `audio_api_hop()` 切分输入，把每次产出追加到输出，最后循环 flush 并校验总数 |

**命令行**：

```powershell
audio_denoise.exe <model_int8.bin> <in.wav> <out.wav> [block_frames] [ainr_flag] [agc_flag]
```

- 第 5 个参数：每块帧数，省略或传 0 时用默认 32 帧（320 ms）；块越大吞吐略高、延迟越大；
- 第 6 个参数：`ainr_flag`，默认 1（启用降噪），传 0 为旁路；
- 第 7 个参数：`agc_flag`，默认 0（关闭 AGC），传 1 启用。

**为什么多申请 16 字节**：`malloc` 只保证 8/16 字节对齐（平台相关），手动对齐后可能前移最多 15 字节，所以要多留空间；释放时用原始指针。

**错误处理**：每一步失败都按“后申请的先释放”顺序清理，避免泄漏。

### 10.11 `build.ps1`

```powershell
$sources = @(
  "src\audio_main.c",
  "src\api\audio_api.c",
  "src\common\audio_common.c",
  "src\common\audio_error.c",
  "src\common\audio_mem.c",
  "src\common\audio_wav_io.c",
  "src\fft\audio_fft_core.c",
  "src\fft\audio_fft_stft.c",
  "src\ainr\audio_ainr_nn.c",
  "src\ainr\audio_ainr_model.c",
  "src\agc\audio_agc.c"
)
cl /nologo /O2 /openmp /utf-8 /W3 /Isrc /Isrc\api /Isrc\common /Isrc\fft /Isrc\ainr /Isrc\agc `
   /Fobuild\ $sources /Febuild\audio_denoise.exe
```

- `/O2`：优化；
- `/openmp`：卷积并行（`OMP_NUM_THREADS` 控制线程数）；
- `/utf-8`：源码统一 UTF-8；
- `/W3`：警告等级，工程保持零警告；
- `/Isrc...`：各模块头文件搜索路径；
- 所有源文件一起编译链接。

---

## 11. C 端内存布局与完整通路

### 11.1 内存池总图

```
pool (16B aligned)
├─ struct AudioApi            （句柄，含 3 个模块结构体）
├─ AudioAinrModel 常驻
│   ├─ conv[7] / gru[4] 结构体数组
│   ├─ erb_M[32*257] / erb_col[257]
│   ├─ LUT[15][256]
│   ├─ conv 权重 + int32 偏置
│   ├─ GRU wzr/bzr/wn/bn
│   ├─ DF w/bias
│   ├─ hstate  [2 层][2 组][128]       ← 跨块保留
│   └─ ghist   [6 帧][2 组][128]       ← 跨块保留
├─ AudioStft 常驻
│   ├─ window / inring / ola / env / out_buf，各 512 点（5*512 float）
│   └─ head_buf / tail_ring，各 pad+1 = 257 点（首尾反射缓存）
├─ AudioCommon
│   ├─ spec_re / spec_im   [N+12][257]  ← 输入谱环
│   └─ out_re  / out_im    [N+6][257]   ← 输出谱环
└─ scratch（STFT 与 AINR 共用，取较大者）
    ├─ STFT: fft re/im
    └─ AINR: f0..f3 [EW] / dec0..dec3 [DW] / mask / mask_lin /
             xin / z/r/rh/n / cat / dfx / dfy
```

所有容量只由 $N = block\_frames$ 决定，$N=32$ 时池约 1.25 MB，与音频时长完全无关。

### 11.2 调用时序（逐 10 ms）

```
调用方每 10 ms 调一次 apply(in + k*hop, hop, out + written)
  ├─ audio_fft_apply：缓存拼帧 + 首尾反射 → spec 环写一帧
  ├─ audio_ainr_apply：凑够 s+N+6 帧且上一块已合成完 → 降噪 [s, s+N)
  ├─ audio_ifft_apply：有降噪谱就合成一帧 → 拷出 ≤ hop 个样本
  ├─ audio_agc_apply：处理本拍新写出的时域样本
  └─ 返回本次产出数（预热阶段为 0）

输入送完后循环调用 flush(out + written, cap)
  ├─ 首次：audio_fft_flush 送尾部反射，置 input_done
  ├─ audio_ainr_apply：把剩余块处理完
  ├─ audio_ifft_apply：合成剩余帧；全部合成后补齐最后一帧 OLA 尾部
  └─ 返回 0 表示排空（总产出 = 输入样本数）
```

单个模型块的内部顺序（`audio_ainr_apply`）：

```
spec 环 [s-6, s+N+5]
  → ERB → f0（N+12 帧）
  → enc0 → f1 → enc1 → f2 → enc2 → f3（每层后清零越界列）
  → f3 requant 到 s_g
  → GRU 逐帧递推（gru_next 起，最多到 s+N+2），写 dec0 与 ghist
  → dec0 → dec1 → dec2 → dec3 → mask（N+6 帧）
  → 逐帧：mask_lin + DF 头 → 深度滤波 → out 谱环 [s, s+N)
```

iSTFT 与模型交替推进：每个块产出后逐帧合成（每拍一帧），`out` 环随即复用。

### 11.3 实测资源

内存池恒为 **1247 KB**（`block_frames=32`），与音频长度无关。以下是 i9-12900H / Windows 11 / MSVC `/O2 /openmp` 的实测（逐 hop 调用 apply + flush）：

| 音频长度 | 内存池 | DSP 耗时（20 线程） | RTF | DSP 耗时（单线程） | RTF |
|---|---|---|---|---|---|
| 1.60 s | 1247 KB | 160 ms | 0.100 | 414 ms | 0.259 |
| 1.74 s | 1247 KB | 135 ms | 0.078 | 414 ms | 0.238 |
| 2.76 s | 1247 KB | 244 ms | 0.088 | 648 ms | 0.234 |
| 7.18 s | 1247 KB | 672 ms | 0.094 | 1604 ms | 0.223 |

- 单线程重复 10 次（7.18 s）：1589–1706 ms，RTF 0.226；单核跑满
- 多线程重复 10 次：596–720 ms，RTF 0.091；CPU 时间远大于 DSP 时间，主要来自 OpenMP 自旋等待，不是纯计算
- 进程峰值工作集 8.2–9.8 MB（池 1.2 MB + CRT/栈/运行时）

**为什么内存恒定**：所有容量都由 `N` 推导（$EW=N+12$、$DW=N+6$），谱环与 scratch 都是定长；整段音频只是被切成 `ceil(T/N)` 个块依次流过同一组缓冲。

---

## 12. 数值一致性验证

### 12.1 Python int8 参考

`denoise/dfn_ref.py` 用 numpy 按 **与 C 完全相同的整数规则** 实现了一遍前向：

- 权重/激活 `round + clamp`；
- `mult` 用 float32；
- 四舍六入用 `np.rint`；
- LUT 索引 `q+128`；
- GRU 四步同 C。

它不与 PyTorch 的 QAT 伪量化共享代码，是独立的“金标准”。

### 12.2 验证结果

| 对比 | 指标 | 结果 |
|---|---|---|
| C 输出 vs Python int8 参考 | SI-SDR | **98.7–103.7 dB** |
| C 输出 vs Python int8 参考 | 最大绝对差 | **3.05e-05**（= 1 个 16-bit LSB） |
| C 输出 vs Python int8 参考 | 平均绝对差 | 约 1e-8 |
| C 输出 vs torch-QAT | SI-SDR | 23.4–30.7 dB |
| Python int8 vs Python QAT | SI-SDR 差 | ≤ 0.25 dB |
| QAT vs 浮点（验证集） | SI-SDR | 15.30 vs 15.32 dB |

**测量方法**：C 与 Python 的输出都先转成 16-bit PCM 再比较，排除写盘格式带来的差异；样本为 8 条测试音频（1.6–7.2 秒）。

**解读**：

- C 与参考的最大差只有 1 个 16-bit LSB，平均差约 1e-8，说明**整数实现与参考在部署精度下逐位一致**；
- C 与 QAT 23–31 dB 是“int8 量化本身”的误差，属于正常范围；
- QAT 只掉 0.02 dB，说明量化策略有效。

### 12.3 复现命令

```powershell
# 全量训练
python train_dfn.py --out work/run_dfn

# 导出 + 自动校验
python export_dfn.py

# 多样本 Python/C 对比（生成 wav + summary.md）
py -3.12 compare_dfn.py

# C 推理
.\c\build\audio_denoise.exe .\c\model\model_int8.bin noisy.wav out.wav
```

---

## 13. 常见问题与调参建议

### Q1：为什么 C 和 torch-QAT 差 25 dB，算错了吗？

不是。torch-QAT 的伪量化在 float 域做 `round(x/s)*s`，而 C 是真正的 int8 存储 + int32 累加 + LUT。两者数学上等价，但：

- 累加顺序不同（float 误差）；
- LUT 的输入是已经量化的 `q_pre`；
- `lrintf` 与 `np.rint` 的舍入在 .5 边界可能差 1。

25–30 dB 是正常量化误差。判断实现是否正确，要看 **C vs Python int8 参考**（98.7–103.7 dB，最大差 1 个 16-bit LSB）。

### Q2：为什么 bin 0 和 Nyquist 的虚部要置 0？

实数信号的 FFT 满足共轭对称，DC 和 Nyquist 的虚部理论上为 0。深度滤波可能引入微小虚部，置 0 保证 iSTFT 输出严格实数。

### Q3：想换 ERB 带数/GRU 隐藏层怎么办？

改 Python 配置后重新训练、导出即可。C 端所有维度都从参数包头读取，不写死；`scan_measure` 会重新推导 `dims` 和 scratch。

### Q4：内存池怎么估？

直接用 `audio_api_get_size`。它只依赖模型与 `block_frames`，**与音频长度无关**：

```
常量部分 ≈ 1.25 MB（N=32）
├─ 模型常驻   ~0.95 MB（权重 + ERB + LUT + GRU 状态/历史）
├─ STFT 常驻   12 KB（5×512 float + 2×257 反射缓冲）
├─ 谱环       (N+12 + N+6) × 257 × 2 × 4 B ≈ 145 KB
└─ scratch    取 STFT 与 AINR 较大者，约 0.2 MB
```

`max_samples` 只是配置合法性字段（要求为正），不参与容量计算；逐拍调用时单次送入长度由 `audio_api_hop()` 决定。想改延迟/吞吐，调 `block_frames` 即可：块越小延迟越低，但 halo 占比上升、吞吐略降。

### Q5：量化掉点太多怎么办？

优先检查：

1. 校准数据是否与真实分布一致（用训练集/验证集，不要用纯静音）；
2. `s_g` 是否过小（GRU 输出饱和）；
3. 是否漏了某层激活的 `s_out`；
4. 是否可以只对敏感层保留更高精度（本工程未启用混合精度）。

### Q6：为什么 GRU 要拆成四步？

因为 GRU 内部有 sigmoid/tanh 和逐元素乘加，无法用一个卷积表达。拆开后：

- 线性层可以用 int8 矩阵乘；
- 激活可以用 LUT；
- 逐元素乘加可以用简单的 int8 运算 + requant。

这样每一步都能独立量化、独立验证。

### Q7：能否直接用 ONNX Runtime？

可以，旧的 `export_onnx.py` 走 QLinearConv 路线。但本工程最终选择自定义 v2 参数包 + C 实现，原因是：

- 无第三方依赖；
- 内存可控（arena）；
- LUT/GRU 拆分与训练端严格对应；
- 便于移植到 MCU/DSP。

---

## 14. 术语表

| 术语 | 含义 |
|---|---|
| STFT | 短时傅里叶变换，时频分析 |
| iSTFT | 逆短时傅里叶变换，频谱还原波形 |
| hop | 帧移，相邻帧起点间隔 |
| bin | 一个频点 |
| ERB | 等效矩形带宽，模拟人耳频率分辨率 |
| mask | 幅度增益，0 表示完全抑制，1 表示保留 |
| DF | Deep Filter，复数深度滤波 |
| QAT | 量化感知训练 |
| PTQ | 训练后量化 |
| LSQ | Learned Step Size Quantization |
| STE | Straight-Through Estimator，直通梯度 |
| per-tensor | 整个张量共用一个 scale |
| per-channel | 每个通道一个 scale |
| LUT | Look-Up Table，查找表 |
| requant | 重新量化，把一种 scale 转成另一种 |
| arena | 线性内存池，只分配不释放 |
| OLA | Overlap-Add，重叠相加合成 |
| SI-SDR | 尺度不变信噪比 |

---

## 附：文件地图

| 路径 | 作用 |
|---|---|
| `denoise/config.py` | 音频/模型配置 |
| `denoise/dsp.py` | STFT/iSTFT、SI-SDR |
| `denoise/erb.py` | ERB 滤波器矩阵 |
| `denoise/dfn.py` | 浮点 DeepFilterNet + 深度滤波 |
| `denoise/dfn_qat.py` | 量化组件、ConvBlock/GRU、BN 折叠、LUT |
| `denoise/dfn_ref.py` | int8 参数提取 + numpy 参考推理 |
| `denoise/data.py` | 数据集与配对测试 |
| `train_dfn.py` | 训练入口（浮点→BN→校准→QAT） |
| `export_dfn.py` | 导出 v2 参数包 + 校验 |
| `c/src/common/audio_mem.*` | 内存池 |
| `c/src/common/audio_wav_io.*` | WAV 读写 |
| `c/src/common/audio_common.*` | 共享上下文 |
| `c/src/fft/audio_fft_core.*` | FFT |
| `c/src/fft/audio_fft_stft.*` | STFT/iSTFT |
| `c/src/ainr/audio_ainr_nn.*` | int8 算子 |
| `c/src/ainr/audio_ainr_model.*` | 模型加载、前向与 VAD |
| `c/src/agc/audio_agc.*` | 自动增益控制 |
| `c/src/api/audio_api.*` | 对外 API |
| `c/src/audio_main.c` | CLI |
| `c/build.ps1` | 构建脚本 |
