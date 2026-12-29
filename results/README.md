# results/

本目录是实测结果的汇总表，所有数字由 `uvbench` 在以下环境跑出：

- GPU：RTX 5070 Ti 16G · PyTorch 2.11 (cu128) · Python 3.13
- 数据：UIEB 全量 890 对（`raw-890` / `reference-890`）；URPC2020 验证集 555 张 4 类

| 文件 | 内容 |
|---|---|
| `uieb_enhancement_full890.csv` | 9 个增强方法在 UIEB 890 对上的 PSNR / SSIM / UIQM / UCIQE / 延迟 |
| `urpc2020_detection_yolov8s.csv` | 增强 → 检测（YOLOv8s）两套协议的 mAP 对比，含种子噪声对照 |
| `urpc2020_detection_yolov8n.csv` | 退化增强训练跨检测器复验（YOLOv8n，12 个模型 × 9 个 held-out 测试条件 = **108 行**：原图/四类/六类等概率/五类 × 3 seed（raw E228/E232/E248、四类 E229/E234/E249、六类等概率 E230/E235/E251、五类 E231/E233/E250）；`delta_vs_same_seed_raw_pp` 为 clean 上相对同种子 raw 的 mAP50-95 绝对差 pp：四类 −1.16/−0.75/−0.40、六类等概率 −1.29/−0.96/−0.71、五类 −0.94/−0.51/−0.57，三配方 × 三 seed 9/9 配对全负；三种子均值四类 −0.77 ± 0.38、五类 −0.67 ± 0.23、六类 −0.99 ± 0.29 pp） |
| `urpc2020_detection_yolov8s_test.csv` | 退化增强训练主实验（YOLOv8s，独立测试集 499 张）：5 配方（原图/四类/五类/六类 25/15/六类等概率）× 2 seed = 10 模型 × 9 条件 = **90 行**；`delta_vs_same_seed_raw_pp` 为 clean 上相对同种子 raw 的 mAP50-95 差 pp（四类 +0.19、五类 +0.16、六类 25/15 +0.33、六类等概率 −0.14，均小于 raw 自身种子差 0.79 pp） |
| `urpc2020_detection_yolov8m_test.csv` | 退化增强训练换大模型复验（YOLOv8m，独立测试集 499 张）：raw（E236 s0 / E240 s1 / E244 s2）、五类（E237 s0 / E241 s1 / E245 s2）、四类（E238 s0 / E242 s1 / E246 s2）、六类等概率（E239 s0 / E243 s1 / E247 s2）× 9 条件 = **108 行**，12 次运行；`delta_vs_same_seed_raw_pp` 仅 clean 有值（五类 +0.18 / −0.05 / −0.13，四类 +0.75 / +0.58 / +0.56，六类 +0.34 / +0.02 / +0.07）；三种子（均值 ± 样本标准差）：原图 clean 50.96 ± 0.12、九项 44.73 ± 0.26；五类 Δclean +0.00 ± 0.16、九项 +5.37 ± 0.35；四类 Δclean **+0.63 ± 0.11**、九项 +5.46 ± 0.31（三种子 × 九条件 27/27 配对全为正）；六类 Δclean +0.14 ± 0.17、九项 +5.68 ± 0.27（逐条件见正文） |
| `verify_identity_full890.csv` / `.json` | identity 基线重跑产物，用于校验本仓库代码与上表一致（PSNR 17.356 / SSIM 0.7676 / UIQM 2.359 / UCIQE 0.5435） |
| `onnx_latency_yolov8s.csv` | 导出 ONNX（opset 17，fp32，42.7 MB）在 onnxruntime CPU 上的单张延迟（中位 26.5 ms，37.7 FPS） |
| `uieb_noref_full890.csv` | 10 组输入（9 方法 + 原图）的额外无参考指标 NIQE / BRISQUE / MUSIQ（pyiqa 0.1.17，全量 890 张均值）+ 原 4 指标并列；NIQE/BRISQUE 越低越好，MUSIQ 越高越好 |

注意：

- `note` 列里标了 `POSSIBLY TRAINED ON UIEB` 的方法只能当上限估计，不能当公平对比；
- 延迟是参考机单次测量，不是严格 benchmark；
- `urpc2020_detection_yolov8m_test.csv`：原图 / 五类 / 四类 / 六类等概率各 3 个 seed（12 次运行）。raw clean 50.87 / 51.09 / 50.91 → 均值 50.96 ± 0.12，极差 0.22 pp；五类 51.05 / 51.04 / 50.78（Δclean +0.18 / −0.05 / −0.13，均值 +0.00 ± 0.16）；四类 51.62 / 51.67 / 51.47（+0.75 / +0.58 / +0.56，均值 **+0.63 ± 0.11**，极差 0.20，三种子 × 九条件 27/27 配对全为正）；六类 51.2062 / 51.1147 / 50.9761（+0.34 / +0.02 / +0.07，均值 **+0.14 ± 0.17**，极差 0.23）。四类的 clean 增益已超出种子波动（最小单次 +0.56 pp 仍超原图极差 0.22 pp 的 2.5 倍），五类无稳定收益或代价。早期 s 侧单 seed 表另有 seed=1 复核 raw（0.8575）；`urpc2020_detection_yolov8n.csv` 四配方各 3 seed（raw clean 48.9138 ± 0.2288、极差 0.46；四类 48.1409 ± 0.3170；六类等概率 47.9268 ± 0.2397；五类 48.2433 ± 0.0833；Δclean 三配方 9/9 为负）；`urpc2020_detection_yolov8s_test.csv` 5 配方各 2 seed（raw clean 极差 0.79）。
