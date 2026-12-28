# 评测协议与口径（v1.0）

本文件把「数字是怎么算出来的」写清楚，方便复现、对表、写论文。

## 1. 数据集

| 数据集 | 规模 | 用途 | 说明 |
|---|---|---|---|
| UIEB | 890 对（raw-890 / reference-890） | 增强指标 | 全量 890 对取平均，未按官方 712/89/89 split 切分（**已知局限**） |
| UIEB challenging-60 | 60 张（无参考） | 无参考指标 | 尚未接入流程 |
| URPC2020 | 验证集 555 张，4 类 | 检测下游 | 类别：海参 holothurian / 海胆 echinus / 扇贝 scallop / 海星 starfish |

## 2. 指标口径

### PSNR / SSIM（有参考）
- 输入统一转 `uint8 RGB`，除以 255 归一到 `[0,1]`
- `skimage.metrics.peak_signal_noise_ratio(ref, pred, data_range=1.0)`
- `skimage.metrics.structural_similarity(ref, pred, data_range=1.0, channel_axis=-1)`
- 尺寸不一致时把 pred 双三次缩放到 ref 尺寸

### UIQM（无参考）
- 公式对齐 FUnIE-GAN 官方仓库 `Evaluation/uqim_utils.py`：`0.0282*UICM + 0.2953*UISM + 3.5753*UIConM`
- 向量化实现；与官方实现逐张对拍误差 < 1e-3（`tests/test_metrics.py::test_uiqm_matches_official_reference`）
- **默认在原始分辨率上计算**；要与 FUnIE-GAN 论文表格对齐，需传 `resize=(256, 256)`

### UCIQE（无参考）
- 对齐 JOU-UIP/UCIQE 官方 Python 版：`cv2.cvtColor(RGB2LAB)`，8-bit 编码
- 系数：`c1=0.4680, c2=0.2745, c3=0.2576`
- 与官方实现误差 < 1e-6（`test_uciqe_matches_official_reference`）

### 延迟
- 单张端到端 wall-clock，RTX 5070 Ti 16G，含前处理
- 各方法来自各自那次实验的测量，测法略有差异（批大小、是否分块），CSV 的 `note` 列有标注
- **属于参考值，不是严格 benchmark**

## 3. 检测链路：协议 A / B

检测器统一为 YOLOv8s（Ultralytics），50 epoch，imgsz=640，batch=16，seed=0，COCO 预训练权重初始化。

### 协议 B：固定检测器，只换输入
- 检测器在 **原图 raw** 上训练（E001 基线）
- 验证时把 val 图先过增强方法，再送检测器
- 衡量：增强作为「预处理插进既有系统」是否即插即用

### 协议 A：检测器在增强域重训
- 用同一个增强方法增强 train 和 val，检测器从 COCO 初始化重新训练 50 epoch
- 衡量：如果从零开始就以增强图为输入，最终检测器能到多少
- 注意：没有做多组种子，协议 A 的数字只作单种子参考

### 对照与置信带
- `E001b`：同设置换 seed=1 重跑 raw，mAP50 0.8575 / mAP50-95 0.5120
- 因此 **yolov8s raw 的种子噪声带 ≤ 0.1pp**；表里小于 0.1pp 的差异不应解读为真实涨跌

## 4. 已知污染风险（必须写在表注里）

- Water-Net / Ucolor / Semi-UIR 使用社区权重，**社区权重可能包含 UIEB 训练样本**
- 这三者只能当「上限估计」，不能用于和自训练方法做公平对比
- Retinexformer 用的是 LOL-v2-real 低光权重，非水下训练，当作「跨域下限」参照
- Uformer（SIDD 去噪权重）实测输出接近恒等（与输入平均绝对差 ≈ 2/255），已剔除出主表

## 5. 尚未覆盖 / 下一步

- UIEB 官方 split 接入（712/89/89）
- 检测多种子（≥3）与置信区间
- 参数量 / FLOPs / 边缘端（Jetson）FPS
- 分割 / 分类下游
- ONNX / TensorRT 导出脚本