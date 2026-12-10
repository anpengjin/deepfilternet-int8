# deepfilternet-int8 — 轻量级 int8 语音降噪

基于 DeepFilterNet 思路的实时语音降噪系统：**ERB 特征 + 分组 GRU + 复数深度滤波**，
训练端使用 PyTorch LSQ 量化感知训练（QAT），导出自定义 v2 int8 参数包，
C 端实现零依赖、运行期零 malloc 的全 int8 推理。

Python（训练/导出/参考实现）与 C（部署推理）输出**逐位一致**
（16-bit PCM 下最大差 1 个 LSB，平均差约 1e-8）。

## 特性

- **全 int8 推理**：per-tensor 权重/激活、BN 折叠进卷积、激活函数 256 项 LUT、GRU 拆步量化
- **无第三方依赖**：C 端仅标准库（含自带 FFT/iSTFT/WAV 读写），C99，MSVC/GCC 均可编译
- **内存池化**：所有内存在 init 一次性规划切分，process 阶段零 malloc、零碎片
- **约 0.9M 参数**，参数包仅 922 KB，含 ERB 矩阵、归一化参数、全部量化 scale 与 LUT
- **模块化 API**：`get_size → init → process → deinit`，STFT/模型/合成三层编排

## 网络结构

```
复数谱 [T][257]
  → ERB 32 带能量 → log 归一化 → int8 特征
  → 编码器 ConvBlock×3（频率 32→16→8→4，BN+ELU）
  → 分组 GRU：2 组 × 2 层，hidden=128，共享激活 scale，逐帧递推
  → 解码器 ConvBlock×3（频率 4→8→16→32，最近邻上采样）
  → mask 头（sigmoid，32 带）+ DF 系数头（5 阶 × 96 bin × 实/虚）
  → 低频 96 bin 复数深度滤波 / 高频实数 mask
  → 复数 iSTFT 输出
```

- 16 kHz 输入，STFT 512 点 / 帧移 256，帧数 `T = 1 + n_samples/256`
- 量化：权重与激活均 per-tensor 对称 int8（LSQ），偏置 int32，
  sigmoid/tanh/ELU/ReLU 全部查表实现，递推误差通过共享 `s_g` 控制

## x86 实测开销

测试环境：**Intel i9-12900H（14C/20T，2.5 GHz）/ Windows 11 / MSVC `/O2` / x64（0x8664）**
程序为单线程纯 C99 实现；数值为 20 条真实测试音频的统计。

### 耗时（DSP 仅 `audio_api_process`，不含读盘与初始化）

| 音频时长 | DSP 耗时 | RTF（实时率） | 内存池 |
|---:|---:|---:|---:|
| 1.74 s | 74 ms | 0.043 | 1.99 MB |
| 2.72 s | 116 ms | 0.043 | 2.59 MB |
| 3.62 s | 167 ms | 0.046 | 3.15 MB |
| 5.10 s | 214 ms | 0.042 | 4.04 MB |
| 7.18 s | 329 ms | 0.046 | 5.32 MB |
| 9.77 s | 379 ms | 0.039 | 6.90 MB |

- **平均 RTF ≈ 0.045，即约 22 倍实时**：处理 1 s 音频仅需 ~45 ms
- 换算成流式语义：实时播放时持续占用 **单核约 4.5%**
- 含读 WAV、加载参数包、池分配的端到端单次运行平均 ~0.30 s（DSP 之外主要是 944 KB 参数包加载与 1.9–6.9 MB 池的 `malloc`/初始化）

### CPU / 内存 / 体积

| 指标 | 数值 | 说明 |
|---|---|---|
| CPU 占用 | 单核 ~84%（持续推理时） | 单线程；回环跑 10 次实测 CPU/墙钟 = 3.063/3.628 s |
| CPU 占用（流式） | 单核 ~4.5% | RTF 口径：实时播放 1 s 音频只需 45 ms 计算 |
| 线程数 | 1 | 无并行，便于嵌入移植 |
| 常驻内存（池） | 1.99 MB @ 1.7 s 音频 | 随帧数线性增长：~0.98 MB 常驻（模型+ERB+LUT）+ 缓存/scratch |
| 常驻内存（池） | 6.90 MB @ 9.8 s 音频 | 上限由 `max_samples` 在 init 前规划确定 |
| 进程工作集 | 12.2 MB @ 7.18 s 音频 | 池 5.3 MB + CRT/运行时开销 |
| 可执行文件 | 190 KB | `audio_denoise.exe`（x64） |
| 模型参数包 | 922 KB | `model_int8.bin`（v2 格式，运行时唯一外部依赖） |
| QAT 权重 | 3.5 MB | `weights/best_qat.pt`（导出参数包的源头） |
| 代码量 | C 1764 行 / Python 2079 行 | 不含文档 |

## 数值验证

| 对比 | 结果 |
|---|---|
| C 输出 vs Python int8 参考 | SI-SDR 97.9–104.0 dB，**最大差 1 个 16-bit LSB** |
| Python int8 vs Python QAT | 差 ≤ 0.28 dB（量化本身误差） |
| QAT vs 浮点（验证集） | 15.01 vs 15.29 dB |

降噪效果（C 端输出 vs 干净参考，测试说话人 p232 未参与训练）：

| 文件 | 加噪 SI-SDR | 降噪后 SI-SDR |
|---|---:|---:|
| p232_001 | 15.48 dB | 22.46 dB |
| p232_002 | 11.32 dB | 21.15 dB |
| p232_003 | 6.74 dB | 20.91 dB |
| p232_005 | 1.86 dB | 13.60 dB |
| p232_010 | 0.88 dB | 7.69 dB |
| p232_020 | 16.24 dB | 21.18 dB |
| p232_050 | 10.48 dB | 17.07 dB |
| p232_100 | 0.27 dB | 18.09 dB |

## 快速开始

```powershell
# 训练（浮点 12 轮 + QAT 8 轮，--smoke 可快速冒烟）
python train_dfn.py --out work/run_dfn

# 导出 v2 int8 参数包（含自动数值校验）
python export_dfn.py

# 编译 C 端（需 MSVC 环境）
powershell -ExecutionPolicy Bypass -File c\build.ps1

# 推理
c\build\audio_denoise.exe c\model\model_int8.bin noisy.wav out.wav

# 多样本 Python/C 对比（生成 wav 与 summary.md）
py -3.12 compare_dfn.py
```

C 端 API 三段式用法（详见 `c/src/api/audio_api.h` 注释）：

```c
AudioApiConfig cfg = { "model_int8.bin", max_samples };
audio_api_get_size(&cfg, &pool_bytes);          // 1) 规划内存池
pool = malloc(pool_bytes);                      // 2) 调用方分配（16 字节对齐）
audio_api_init(&api, pool, pool_bytes, &cfg);   // 3) 加载参数包并切分内存
audio_api_process(api, in, n_samples, out);     // 4) 反复处理，零 malloc
audio_api_deinit(api); free(pool);              // 5) 清理并释放整池
```

## 仓库结构

```
├── denoise/            # Python 训练库
│   ├── config.py       #   音频/路径配置
│   ├── dsp.py          #   STFT/iSTFT、SI-SDR
│   ├── erb.py          #   ERB 滤波器组（Slaney）
│   ├── dfn.py          #   DeepFilterNet 浮点网络 + 深度滤波
│   ├── dfn_qat.py      #   LSQ 量化组件 / BN 折叠 / LUT 生成
│   ├── dfn_ref.py      #   v2 参数包打包 + numpy 整数参考推理
│   ├── lsq.py          #   旧模型（膨胀卷积）量化组件
│   ├── model.py        #   旧模型网络
│   └── data.py         #   DEMAND 数据集加载
├── train_dfn.py        # 训练入口：浮点 → 折 BN → 校准 → QAT
├── export_dfn.py       # 导出 v2 参数包 + 一致性检查
├── compare_dfn.py      # C / Python int8 / Python QAT 多样本对比
├── weights/            # 训练权重与参数包
├── c/
│   ├── src/
│   │   ├── common/     #   内存池 / WAV IO / 模块间共享上下文
│   │   ├── fft/        #   radix-2 FFT 与 STFT/iSTFT
│   │   ├── ainr/       #   int8 算子（conv/linear/GRU）与模型前向
│   │   ├── api/        #   对外统一 API 与内存规划
│   │   └── audio_main.c#   CLI 示例
│   ├── model/          #   model_int8.bin（C 默认加载路径）
│   └── build.ps1       #   构建脚本
└── docs/               # 全流程详解文档
```

## 文档

从训练、量化原理、参数包格式到 C 端每份源码的逐文件讲解，见
**[docs/DFN_int8_全流程详解.md](docs/DFN_int8_全流程详解.md)**。
