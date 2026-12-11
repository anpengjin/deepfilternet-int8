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
- **逐 10 ms 流式**：每次 apply 送入一个 hop（160 点），FFT 模块缓存拼 512 点帧，
  降噪后合成同样 10 ms 输出；启动阶段有固定前视时延
- **常量内存**：分块流式推理，内存池约 1.2 MB，与音频时长无关
- **约 0.9M 参数**，参数包仅 922 KB，含 ERB 矩阵、归一化参数、全部量化 scale 与 LUT
- **内置 VAD 与 AGC**：AINR 逐帧输出 VAD 标志到共享上下文，AGC 按 VAD 门控把电平自适应用到 -3 dBFS
- **模块可开关**：`ainr_flag` / `agc_flag` 由外部配置，可单独旁路降噪或关闭增益
- **模块化 API**：`get_size → init → apply → flush → deinit`，STFT/模型/AGC/FFT 四段编排
- **分段错误码**：每个模块独占 1000 个编号（FFT -1xxx、AINR -2xxx、AGC -3xxx、common -4xxx、WAV -5xxx、app -6xxx），跨模块由 API 叠加（`-10000 + 内层码`，如 -12002），无裸 `-1`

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

- 16 kHz 输入，STFT 512 点 / 帧移 160（10 ms/帧），帧数 $T = 1 + n_{\mathrm{samples}}/160$
- **常量内存流式推理**：C 端按 `block_frames`（默认 32 帧 = 320 ms）分块推进，
  内存池大小与音频时长无关（约 1.2 MB，含模型权重）
- 量化：权重与激活均 per-tensor 对称 int8（LSQ），偏置 int32，
  sigmoid/tanh/ELU/ReLU 全部查表实现，递推误差通过共享 `s_g` 控制

## x86 实测开销

测试环境：**Intel i9-12900H（14C/20T，2.5 GHz）/ Windows 11 / MSVC `/O2 /openmp` / x64（0x8664）**
C 端按 hop（10 ms）逐拍送入、按 32 帧（320 ms）一块推理，内存池恒定 1247 KB；数值为真实测试音频的统计。

### 耗时（逐 hop 调用 `audio_api_apply` + `audio_api_flush`，不含读盘与初始化）

默认 OpenMP 多线程（20 线程）：

| 音频时长 | DSP 耗时 | RTF | 内存池 |
|---:|---:|---:|---:|
| 1.60 s | 160 ms | 0.100 | 1247 KB |
| 1.73 s | 155 ms | 0.090 | 1247 KB |
| 1.74 s | 135 ms | 0.078 | 1247 KB |
| 2.72 s | 249 ms | 0.092 | 1247 KB |
| 2.76 s | 244 ms | 0.088 | 1247 KB |
| 3.62 s | 316 ms | 0.087 | 1247 KB |
| 6.25 s | 517 ms | 0.083 | 1247 KB |
| 7.18 s | 672 ms | 0.094 | 1247 KB |

单线程（`OMP_NUM_THREADS=1`）：

| 音频时长 | DSP 耗时 | RTF | 内存池 |
|---:|---:|---:|---:|
| 1.60 s | 414 ms | 0.259 | 1247 KB |
| 1.73 s | 413 ms | 0.238 | 1247 KB |
| 1.74 s | 414 ms | 0.238 | 1247 KB |
| 2.72 s | 633 ms | 0.233 | 1247 KB |
| 2.76 s | 648 ms | 0.234 | 1247 KB |
| 3.62 s | 843 ms | 0.233 | 1247 KB |
| 6.25 s | 1383 ms | 0.221 | 1247 KB |
| 7.18 s | 1604 ms | 0.223 | 1247 KB |

- **多线程平均 RTF ≈ 0.09（约 11 倍实时）**；单线程平均 RTF ≈ 0.23（约 4.3 倍实时）
- 换算成流式语义：实时播放 1 s 音频，多线程约 90 ms、单线程约 230 ms 计算量
- 10 次重复（7.18 s 音频）：多线程 RTF 0.091（596–720 ms），单线程 RTF 0.226（1589–1706 ms）
- 内存池 1247 KB 与音频时长、`max_samples` 都无关，只随 `block_frames` 变化
- 每拍调用开销（FFT/iFFT 逐样本喂入、AGC 分段）已包含在上述数值内

### CPU / 内存 / 体积

| 指标 | 数值 | 说明 |
|---|---|---|
| CPU 占用（单线程） | 单核 ~99% | 7.18 s 音频：DSP 1.60 s |
| CPU 占用（流式） | 单核等效 ~23%（单线程）/ ~9%（多线程） | RTF 口径 |
| 线程数 | 1 或 20 | OpenMP 并行卷积；`OMP_NUM_THREADS=1` 可退化为单线程 |
| 常驻内存（池） | **1247 KB（恒定）** | 模型+ERB+LUT+GRU 状态、谱环、反射缓冲、scratch；与时长无关 |
| 进程工作集 | 8.2–9.8 MB | 池 1.2 MB + CRT/运行时/栈开销 |
| 可执行文件 | 193 KB | `audio_denoise.exe`（x64） |
| 模型参数包 | 922 KB | `model_int8.bin`（v2 格式，运行时唯一外部依赖） |
| QAT 权重 | 3.5 MB | `weights/best_qat.pt`（导出参数包的源头） |
| 代码量 | C 1885 行 / Python 2079 行 | 不含文档 |

## 数值验证

| 对比 | 结果 |
|---|---|
| C 输出 vs Python int8 参考 | SI-SDR 98.7–103.7 dB，**最大差 1 个 16-bit LSB** |
| Python int8 vs Python QAT | 差 ≤ 0.25 dB（量化本身误差） |
| QAT vs 浮点（验证集） | 15.30 vs 15.32 dB |

降噪效果（C 端输出 vs 干净参考，测试说话人 p232 未参与训练）：

| 文件 | 加噪 SI-SDR | 降噪后 SI-SDR |
|---|---:|---:|
| p232_001 | 15.48 dB | 24.21 dB |
| p232_002 | 11.32 dB | 22.01 dB |
| p232_003 | 6.74 dB | 20.99 dB |
| p232_005 | 1.86 dB | 13.95 dB |
| p232_010 | 0.88 dB | 8.07 dB |
| p232_020 | 16.24 dB | 21.68 dB |
| p232_050 | 10.48 dB | 17.45 dB |
| p232_100 | 0.27 dB | 19.08 dB |

## 快速开始

```powershell
# 训练（浮点 12 轮 + QAT 8 轮，--smoke 可快速冒烟）
python train_dfn.py --out work/run_dfn

# 导出 v2 int8 参数包（含自动数值校验）
python export_dfn.py

# 编译 C 端（需 MSVC 环境）
powershell -ExecutionPolicy Bypass -File c\build.ps1

# 推理（可选参数：每块帧数 / ainr_flag / agc_flag）
c\build\audio_denoise.exe c\model\model_int8.bin noisy.wav out.wav [block_frames] [ainr_flag] [agc_flag]
# 例：降噪 + AGC
c\build\audio_denoise.exe c\model\model_int8.bin noisy.wav out.wav 0 1 1

# 多样本 Python/C 对比（生成 wav 与 summary.md）
py -3.12 compare_dfn.py
```

C 端 API 流式用法（详见 `c/src/api/audio_api.h` 注释）：

```c
/* model_path / max_samples(仅校验) / block_frames(0=默认 32 帧=320 ms)
 * ainr_flag: 1 启用降噪 / 0 旁路；agc_flag: 1 启用 AGC(-3 dBFS) / 0 关闭 */
AudioApiConfig cfg = { "model_int8.bin", max_samples, 0, 1, 0 };
audio_api_get_size(&cfg, &pool_bytes);          // 1) 规划内存池（与音频长度无关）
pool = malloc(pool_bytes);                      // 2) 调用方分配（16 字节对齐）
audio_api_init(&api, pool, pool_bytes, &cfg);   // 3) 加载参数包并切分内存
const int hop = audio_api_hop(api);             // 4) 一拍的采样点数（10 ms = 160）
int fed = 0, written = 0;
while (fed < n_samples) {                       // 5) 逐拍送入，产出追加到输出
    int n = (n_samples - fed < hop) ? n_samples - fed : hop;
    int produced = audio_api_apply(api, in + fed, n, out + written);
    fed += n;
    written += produced;                        //    预热阶段 produced 可能为 0
}
int produced = 0;
do {                                            // 6) 排空尾部
    produced = audio_api_flush(api, out + written, n_samples - written);
    if (produced > 0) written += produced;
} while (produced > 0);                         //    完成后 written == n_samples
audio_api_deinit(api); free(pool);              // 7) 清理并释放整池
```

单次送入长度由 `audio_api_hop` 决定（1..hop 个样本）；内存池只取决于模型与
`block_frames`，因此一段 10 秒音频和一段 10 分钟音频使用同一块约 1.2 MB 的池。
输出相对输入有固定时延（反射 256 点 + 一帧 + 分块前视 38 帧），属正常流式前视。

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
│   │   ├── ainr/       #   int8 算子（conv/linear/GRU）与模型前向、VAD
│   │   ├── agc/        #   自动增益控制（VAD 门控，目标 -3 dBFS）
│   │   ├── api/        #   对外统一 API 与内存规划
│   │   └── audio_main.c#   CLI 示例
│   ├── model/          #   model_int8.bin（C 默认加载路径）
│   └── build.ps1       #   构建脚本
└── docs/               # 全流程详解文档
```

## 文档

从训练、量化原理、参数包格式到 C 端每份源码的逐文件讲解，见
**[docs/DFN_int8_全流程详解.md](docs/DFN_int8_全流程详解.md)**；
AGC 的电平平滑、快压慢放、峰值保护与调参说明见
**[docs/AGC_原理详解.md](docs/AGC_原理详解.md)**。
