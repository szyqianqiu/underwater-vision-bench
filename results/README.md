# results/

本目录是实测结果的汇总表，所有数字由 `uvbench` 在以下环境跑出：

- GPU：RTX 5070 Ti 16G · PyTorch 2.11 (cu128) · Python 3.13
- 数据：UIEB 全量 890 对（`raw-890` / `reference-890`）；URPC2020 验证集 555 张 4 类

| 文件 | 内容 |
|---|---|
| `uieb_enhancement_full890.csv` | 9 个增强方法在 UIEB 890 对上的 PSNR / SSIM / UIQM / UCIQE / 延迟 |
| `urpc2020_detection_yolov8s.csv` | 增强 → 检测（YOLOv8s）两套协议的 mAP 对比，含种子噪声对照 |
| `urpc2020_detection_yolov8n.csv` | 退化增强训练跨检测器复验（YOLOv8n，8 个模型 × 9 个 held-out 测试条件 = 72 行：原图/四类/六类等概率/五类 × 2 seed；`delta_vs_same_seed_raw_pp` 为 clean 上相对同种子 raw 的 mAP50-95 绝对差 pp，三配方 6/6 为负：−1.16/−0.75、−1.29/−0.96、−0.94/−0.51） |
| `urpc2020_detection_yolov8s_test.csv` | 退化增强训练主实验（YOLOv8s，独立测试集 499 张）：5 配方（原图/四类/五类/六类 25/15/六类等概率）× 2 seed = 10 模型 × 9 条件 = **90 行**；`delta_vs_same_seed_raw_pp` 为 clean 上相对同种子 raw 的 mAP50-95 差 pp（四类 +0.19、五类 +0.16、六类 25/15 +0.33、六类等概率 −0.14，均小于 raw 自身种子差 0.79 pp） |
| `urpc2020_detection_yolov8m_test.csv` | 退化增强训练换大模型复验（YOLOv8m，独立测试集 499 张）：raw（E236 s0 / E240 s1）、五类（E237 s0 / E241 s1）、四类（E238 s0 / E242 s1）、六类（E239 s0）× 9 条件 = **63 行**，7 次运行；`delta_vs_same_seed_raw_pp` 仅 clean 有值（五类 +0.18 / −0.05，四类 +0.75 / +0.58，六类 +0.34）；五类 2-seed 均值：九项 44.62→50.16（+5.53）、deg3 +11.42、deg3s +24.19、clean +0.06 pp；四类 2-seed 均值：九项 +5.58、clean +0.67 pp |
| `verify_identity_full890.csv` / `.json` | identity 基线重跑产物，用于校验本仓库代码与上表一致（PSNR 17.356 / SSIM 0.7676 / UIQM 2.359 / UCIQE 0.5435） |
| `onnx_latency_yolov8s.csv` | 导出 ONNX（opset 17，fp32，42.7 MB）在 onnxruntime CPU 上的单张延迟（中位 26.5 ms，37.7 FPS） |
| `uieb_noref_full890.csv` | 10 组输入（9 方法 + 原图）的额外无参考指标 NIQE / BRISQUE / MUSIQ（pyiqa 0.1.17，全量 890 张均值）+ 原 4 指标并列；NIQE/BRISQUE 越低越好，MUSIQ 越高越好 |

注意：

- `note` 列里标了 `POSSIBLY TRAINED ON UIEB` 的方法只能当上限估计，不能当公平对比；
- 延迟是参考机单次测量，不是严格 benchmark；
- `urpc2020_detection_yolov8m_test.csv`：raw 与五类各 2 个 seed（raw clean 50.87 / 51.09 → 极差 0.22 pp；五类 2-seed 均值 Δclean +0.06 pp），四类 2 个 seed（clean +0.75 / +0.58，2-seed 均值 +0.67 pp，9 条件两种子同号 9/9），六类仅 seed 0（+0.34，对照 0.22 pp 的 raw 种子极差）；早期 s 侧单 seed 表另有 seed=1 复核 raw（0.8575），种子噪声带 ≤ 0.1pp；`urpc2020_detection_yolov8n.csv` 里的 YOLOv8n 退化增强训练实验四配方各有 2 个 seed，极差见逐行原始值（raw clean 0.46 pp、四类 clean 0.05 pp、六类等概率 0.13 pp、五类 0.03 pp）。`urpc2020_detection_yolov8s_test.csv` 的 5 配方各 2 个 seed（raw clean 极差 0.79 pp）。
