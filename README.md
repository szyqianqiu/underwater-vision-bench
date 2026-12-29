# underwater-vision-bench

> 一个轻量的水下图像增强 / 检测评测工具箱：**四个核心指标**（PSNR、SSIM、UIQM、UCIQE，另附可选的 NIQE / BRISQUE / MUSIQ 无参考指标）+ **四个无权重传统基线** + **一份可以直接对表的基线数字**。
> 不需要深度学习框架也能跑；指标与官方实现逐张对拍过（`pytest` 8 项全过）。

---

## 1. 这个仓库解决什么问题

水下视觉论文和项目里，有两件事常年说不清楚：

1. **指标口径不统一。** UIQM / UCIQE 各家实现细节不同（缩放尺寸、色彩空间、分块大小），同一张图能算出不同的数；PSNR / SSIM 的归一化范围也经常被含糊处理。
2. **增强指标和下游任务脱节。** 论文里「UIQM 更高」的增强方法，接到检测器前面常常反而掉点——但很少有人把两条链路的数字放在同一张表里。

这个仓库就是为这两件事准备的：

- `uvbench/metrics.py`：PSNR / SSIM（skimage，[0,1]）+ UIQM（对齐 FUnIE-GAN 官方 `uqim_utils.py`）+ UCIQE（对齐 JOU-UIP 官方 Python 版），有逐张对拍测试；
- `uvbench/enhance.py`：4 个不需要预训练权重的基线（identity / CLAHE / UWB / UDCP），一条命令跑完 UIEB 全量 890 张；
- `results/`：我本机实测的增强基线表 + 检测链路两套协议（A/B）的对比表，可以直接拿来当参照系。

---

## 2. 现在测出的数字

**环境**：RTX 5070 Ti 16G / PyTorch 2.11 (cu128) / Python 3.13。
**数据**：UIEB 全量 890 对（`raw-890` 对 `reference-890`）；检测用 URPC2020 验证集（555 张，4 类：海参 / 海胆 / 扇贝 / 海星）。

### 2.1 增强基线（UIEB 890 对全量）

| 方法 | PSNR↑ | SSIM↑ | UIQM↑ | UCIQE↑ | 延迟 ms/张 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| identity（不增强） | 17.3555 | 0.7676 | 2.3592 | 0.5435 | 0.0 | 下界参照 |
| CLAHE（LAB-L） | 17.6469 | 0.8195 | 2.4508 | 0.5645 | 4.2 | 无权重 |
| UWB（红通道补偿+灰度世界） | 17.6591 | 0.8003 | 2.6688 | 0.5663 | 49.9 | 无权重 |
| UDCP（水下暗通道） | 12.6182 | 0.6282 | 2.0336 | 0.5965 | 161.4 | 无权重 |
| FUnIE-GAN | 16.7906 | 0.6316 | 2.6014 | 0.5640 | 1.15 | 官方权重，256 尺度 |
| Water-Net | 22.9113 | 0.8746 | 3.0046 | 0.5999 | 112.0 | ⚠ 权重可能见过 UIEB |
| Ucolor | 22.8630 | 0.8981 | 3.0076 | 0.5940 | 833.93 | ⚠ 权重可能见过 UIEB |
| Retinexformer | 15.0579 | 0.6169 | 2.4654 | 0.5379 | 312.44 | 低光 LOL-v2 权重，跨域下限 |
| Semi-UIR | 23.8585 | 0.9126 | 2.9146 | 0.6088 | 359.81 | ⚠ 权重可能见过 UIEB |

> ⚠ 标注的三行是社区权重、**可能包含 UIEB 训练样本**，只能当「上限估计」看，不能当公平对比。
> 完整表（含 std / 口径 / 备注）：[`results/uieb_enhancement_full890.csv`](results/uieb_enhancement_full890.csv)

定性对比（UIEB 样例，3 行 × 6 列：Raw / CLAHE / UWB / UDCP / FUnIE-GAN / Reference）：

![qualitative comparison on UIEB](docs/figs/qual_compare_uieb.png)

三条能直接写进论文/博客的观察：

- **UIQM 高 ≠ PSNR 高。** UWB 的 UIQM（2.6688）比 FUnIE-GAN（2.6014）高，但 PSNR 只差 0.87 dB 的 `identity`——无参考指标会被对比度/锐化「骗」。
- **无参考指标和参考指标会在同一张图上打架。** UDCP 的 UCIQE 排第 3（0.5965），PSNR 却垫底（12.62，比不增强还低 4.7 dB）。
- **跨域权重会掉到 identity 以下。** 非水下训练的 Retinexformer，四个指标全部低于不增强——拿它当「深水增强」用是负收益。

**再补三把无参考尺子（NIQE↓ / BRISQUE↓ / MUSIQ↑，pyiqa 0.1.17，全量 890 张）：换尺子，名次就翻。**

- NIQE 把 CLAHE 排第 1（3.53），却把 **Water-Net（4.39）排到不增强的原始图（4.32）之后**；BRISQUE 反过来把 Water-Net 排第 1（17.15）、CLAHE 只排第 6（24.03）。
- MUSIQ 把 Semi-UIR 排第 1（54.10）；UIQM 第 1 的 Ucolor 在 MUSIQ 只排第 5（51.85，低于原始图 51.97）。
- 三把尺子彼此也不一致：10 方法 Spearman，NIQE–UIQM 仅 **0.04**，NIQE–BRISQUE 0.59，NIQE–MUSIQ 0.72。
- 数字：[`results/uieb_noref_full890.csv`](results/uieb_noref_full890.csv)。复现：`tools/eval_noref.py`（顶部可改输入/输出目录；需 `pip install pyiqa`）。

![rank flip under 7 metrics](docs/figs/noref_rank_flip_uieb890.png)

同一批 890 张图、同一组方法，7 把尺子（PSNR/SSIM/UIQM/UCIQE/NIQE/BRISQUE/MUSIQ）给出的名次热图（1=最好）。

### 2.2 增强 → 检测：两套协议，结论完全不同

检测器 YOLOv8s（50 epoch / 640 / seed 0），原始图基线 **mAP50 = 0.8576**、mAP50-95 = 0.5129。

| 方法 | 协议 B（检测器只见过原图） | 协议 A（检测器在增强图上重训） |
|---|---:|---:|
| FUnIE-GAN | 0.5035（−41.3%） | 0.8182（−4.6%） |
| Water-Net | 0.5375（−37.3%） | 0.8486（−1.1%） |
| Ucolor | 0.7258（−15.4%） | — |
| Retinexformer | 0.6982（−18.6%） | — |
| Semi-UIR | 0.6368（−25.7%） | — |
| CLAHE | 0.7394（−13.8%） | 0.8436（−1.6%） |
| UWB | 0.5421（−36.8%） | 0.8547（−0.3%） |
| UDCP | 0.6527（−23.9%） | 0.8399（−2.1%） |

- **协议 B（先增强、再用原图训练好的检测器）全线掉点，最多掉 41 个点。** 增强引入的分布偏移把检测器打穿了。
- **协议 A（检测器在增强域重训）基本能追回损失。** UWB 的 mAP50 只差 0.3 个点、mAP50-95 甚至 +0.4pp（都在种子噪声带内，算持平）；CLAHE 只掉 1.6 个点。
- 用检测损失去微调增强器（冻结检测器、只训生成器 15 epoch）能把 FUnIE-GAN 从 0.5035 拉回 0.8455，但**仍低于原图 0.8576**。

> 完整表：[`results/urpc2020_detection_yolov8s.csv`](results/urpc2020_detection_yolov8s.csv)；协议定义见 [`docs/protocol.md`](docs/protocol.md)

**延伸：把检测器换小一号 / 大一号（YOLOv8n / s / m）、训练时掺退化图，结论还成立吗？**（三规模 × 五配方 × 3 seed，独立测试 499 张；45/45 次训练全部完成）

另一条被我们测过的路不是「先增强再检测」，而是「训练检测器时就把退化图掺进去」（从 COCO 重训 50 epoch，最佳轮按原 555 张 clean val 选）：**四类** = clean/deg1/deg2/deg3 各 25%；**五类** = clean 25% + deg1/deg2/deg3/deg5b 各 18.75%；**六类等概率** = clean/deg1/deg2/deg3/deg4g/deg5m 各 1/6；**六类 25/15** = clean 25% + 五种退化各 15%（三规模各 3 seed）。每格 3 个 seed，训练种子与退化抽样 RNG 同时变；三个 seed 共用同一批 499 张 test。

三规模三 seed 定盘（test 499，mAP50-95 %；± 为三 seed 样本标准差；Δ 为同种子配对差，pp；逐条件数字见正文表 4.15-12 ~ 4.15-19）：

| 检测器 | 配方 | clean（均值 ± sd） | Δclean（均值 ± sd） | 九项均值 ± sd | Δ九项（均值） |
|---|---|---:|---:|---:|---:|
| YOLOv8n | 原图 | 48.9138 ± 0.2288 | — | 42.5592 ± 0.0635 | — |
| YOLOv8n | 四类 | 48.1409 ± 0.3170 | −0.7730 ± 0.3821 | 46.8282 ± 0.2599 | +4.2690 |
| YOLOv8n | 五类 | 48.2433 ± 0.0833 | −0.6705 ± 0.2322 | 47.3213 ± 0.1024 | +4.7621 |
| YOLOv8n | 六类等概率 | 47.9268 ± 0.2397 | −0.9870 ± 0.2873 | 47.2118 ± 0.1618 | +4.6526 |
| YOLOv8n | 六类 25/15 | 47.9956 ± 0.1702 | −0.9182 ± 0.3945 | 47.1956 ± 0.2415 | +4.6364 |
| YOLOv8s | 原图 | 50.4552 ± 0.5676 | — | 43.8213 ± 0.5837 | — |
| YOLOv8s | 四类 | 50.3544 ± 0.0934 | −0.1008 ± 0.6448 | 49.3379 ± 0.1853 | +5.5166 |
| YOLOv8s | 五类 | 50.3545 ± 0.0913 | −0.1008 ± 0.5416 | 49.5070 ± 0.0852 | +5.6856 |
| YOLOv8s | 六类等概率 | 50.2330 ± 0.2833 | −0.2222 ± 0.3210 | 49.6924 ± 0.3253 | +5.8711 |
| YOLOv8s | 六类 25/15 | 50.5593 ± 0.1126 | +0.1040 ± 0.6350 | 49.6716 ± 0.1847 | +5.8503 |
| YOLOv8m | 原图 | 50.9550 ± 0.1192 | — | 44.7303 ± 0.2614 | — |
| YOLOv8m | 四类 | 51.5867 ± 0.1051 | +0.6317 ± 0.1062 | 50.1916 ± 0.0547 | +5.4613 |
| YOLOv8m | 五类 | 50.9551 ± 0.1539 | +0.0001 ± 0.1593 | 50.1027 ± 0.0974 | +5.3724 |
| YOLOv8m | 六类等概率 | 51.0990 ± 0.1158 | +0.1440 ± 0.1695 | 50.4137 ± 0.0316 | +5.6834 |
| YOLOv8m | 六类 25/15 | 51.2068 ± 0.1425 | +0.2518 ± 0.1875 | 50.4955 ± 0.1392 | +5.7652 |

- **退化鲁棒性大幅提升，三规模 × 五配方 × 三 seed 全部一致**：九项均值增益 +4.27 ~ +5.87 pp（n +4.27 ~ +4.76、s +5.52 ~ +5.87、m +5.37 ~ +5.77）；没见过的强复合退化 deg3s 逐条件配对 +21 ~ +25 pp（n +21.2 ~ +21.4、s +24.1 ~ +24.9、m +24.2 ~ +24.5）；同族 deg1/deg2/deg3 三 seed 均值 +5.87 ~ +6.83 / +1.62 ~ +2.96 / +11.15 ~ +12.84 pp。
- **clean 侧可重复的代价只在最小模型 YOLOv8n**：五配方 × 三 seed = 15/15 配对全负（−0.40 ~ −1.34 pp）；三 seed 均值 四类 −0.7730 ± 0.3821、五类 −0.6705 ± 0.2322、六类等概率 −0.9870 ± 0.2873、六类 25/15 −0.9182 ± 0.3945 pp。
- **YOLOv8s 上既测不出 clean 代价、也测不出 clean 收益**：五配方 Δclean 均值都在 ±0.25 pp 内（−0.2222 ~ +0.1040 pp）且随种子变号（seed 0、2 为负，seed 1 为正）；raw 自身三 seed 极差 1.1010 pp（sd 0.5676）是三规模里最大的种子噪声，所以 s 上 ±0.5 pp 级的单次 Δ 不可单独解读。
- **YOLOv8m 上四类是最稳的 clean 正余量**（+0.6317 ± 0.1062 pp，27/27 配对全正）；六类 25/15 +0.2518 ± 0.1875 pp（三 seed 与 27/27 配对全正，方向与四类一致，但 mean/sd = 1.34 只算第二例）；六类等概率 +0.1440 ± 0.1695、五类 +0.0001 ± 0.1593 pp 仍在噪声内。
- **容量阶梯只能当方向**：三 seed Δclean 均值 四类 −0.77（n）→ −0.10（s）→ +0.63（m）、五类 −0.67 → −0.10 → +0.00、六类等概率 −0.99 → −0.22 → +0.14、六类 25/15 −0.92 → +0.10 → +0.25，四个配方都逐级回升，但 s 侧 sd（0.54–0.64 pp）远大于梯级本身（0.1–0.2 pp），「容量越大代价越小」无法在 s 上验证。
- **按最痛因子选族**在三规模三 seed 上复现：五类在 deg5b/deg5m 上最高（s 侧三 seed 均值 +2.16 / +2.57 pp），两版六类的 deg4g 是唯一三 seed 全正的跨族项（s 侧等概率 +0.92 ± 0.23、25/15 +1.07 ± 0.28 pp；m 侧 +1.25 / +1.31 pp），四类在四个未训练族上 n 侧略负（−0.04 ~ −0.71 pp）、s/m 侧多数居零附近（最高 +1.02 pp）。
- 完整数据：[`results/urpc2020_detection_yolov8n.csv`](results/urpc2020_detection_yolov8n.csv)（15 模型 × 9 条件 = 135 行）、[`results/urpc2020_detection_yolov8s_test.csv`](results/urpc2020_detection_yolov8s_test.csv)（15 模型 × 9 条件 = 135 行）、[`results/urpc2020_detection_yolov8m_test.csv`](results/urpc2020_detection_yolov8m_test.csv)（15 模型 × 9 条件 = 135 行），均含 `delta_vs_same_seed_raw_pp` 列；三份表合计 45 次训练（3 规模 × 5 配方 × 3 seed 全网格）。

**八种合成退化长什么样**（URPC2020 独立测试集同一张样例 000095；副标题为 YOLOv8n-raw 在该条件下的 mAP50-95）：

![synthetic degradation samples](docs/figs/degrade_samples_urpc2020.png)

原图 49.1 → deg1 偏色低对比 42.9 / deg2 模糊轻雾 46.8 / deg3 复合 36.5 / deg3s 更强复合 19.9 / deg4g 绿偏 47.8 / deg5m 运动模糊+低照度 45.4 / deg5b 只运动模糊 45.9 / deg5l 只降亮度 48.9——**伤检测的主因是复合退化与运动模糊，单纯偏色或降亮度几乎不掉**，这也是「按最痛因子选族」的依据。

### 2.3 演示视频（30 秒）

[`demo/underwater_demo.mp4`](demo/underwater_demo.mp4) —— 同一个 YOLOv8s 检测器，左边原图、右边 CLAHE 增强，逐张对比检出框数量。

重跑（需要 `ultralytics` 和自训练的检测器权重，权重不入仓）：

```bash
python demo/demo.py --weights /path/to/E001_best.pt \
    --images /path/to/URPC2020/yolo/images/val --out demo/underwater_demo.mp4 --n 6
```

### 2.4 ONNX 导出与 CPU 延迟

`tools/onnx_latency.py` 测单张延迟（onnxruntime 1.32，CPU only，batch=1，不含前处理；RTX 5070 Ti 机器上测得）：

| 模型 | 大小 | opset | 精度（ultralytics 复评） | CPU 延迟中位 | CPU 吞吐 |
|---|---|---:|---|---:|---:|
| YOLOv8s（E001，raw 训练）fp32 | 42.7 MB | 17 | mAP50 0.8507 / mAP50-95 0.5094 | 26.5 ms（p95 27.6） | 37.7 FPS |

> ONNX 复评的 mAP50 比 PyTorch 的 0.8576 低 0.69 pp（后处理/精度路径差异），这里如实记录；延迟是 CPU-only 数字，GPU / TensorRT 未测。

---

## 3. 怎么跑

```bash
pip install -r requirements.txt

# 1) 指标对拍测试（不需要 GPU、不需要数据）
python -m pytest tests -q

# 2) 直接跑内置基线：UIEB 全量 890 张
python -m uvbench.evaluate --uieb_root /path/to/UIEB --method clahe \
    --out results/clahe.csv --save_preds out/clahe

# 3) 评你自己的方法：把输出图和 reference 同名放好
python -m uvbench.evaluate --pred_dir out/my_method --ref_dir /path/to/UIEB/reference-890 \
    --out results/my_method.csv
```

`--out` 写逐图 CSV（`name,psnr,ssim,uiqm,uciqe,time_ms` + 末行 `MEAN`），同名 `.json` 写带 std / median 的汇总。
`--limit 20` 可以只跑前 20 张做冒烟。

**复现校验**：本仓库里 `results/verify_identity_full890.csv` 是 identity 基线在 UIEB 890 张上的重跑结果，PSNR 17.356 / SSIM 0.7676 / UIQM 2.359 / UCIQE 0.5435，与 2.1 表一致。

---

## 4. 目录结构

```
underwater-vision-bench/
├── uvbench/
│   ├── metrics.py      # PSNR / SSIM / UIQM / UCIQE
│   ├── dataset.py      # UIEB 配对读取（raw-890 / reference-890 / challenging-60）
│   ├── enhance.py      # identity / clahe / uwb / udcp
│   └── evaluate.py     # 评测 CLI
├── tests/
│   ├── test_metrics.py # 8 项：含 UIQM/UCIQE 与官方实现逐张对拍
│   └── reference_impl.py
├── results/
│   ├── uieb_enhancement_full890.csv
│   ├── uieb_noref_full890.csv       # NIQE / BRISQUE / MUSIQ 全量 890
│   ├── urpc2020_detection_yolov8s.csv
│   ├── urpc2020_detection_yolov8s_test.csv  # 退化增强训练 × YOLOv8s 测试集（5 配方 × 3 seed，135 行）
│   ├── urpc2020_detection_yolov8n.csv  # 退化增强训练 × YOLOv8n（5 配方 × 3 seed，135 行）
│   ├── urpc2020_detection_yolov8m_test.csv  # 退化增强训练 × YOLOv8m 测试集（5 配方 × 3 seed，135 行）
│   ├── onnx_latency_yolov8s.csv
│   └── verify_identity_full890.csv
├── demo/
│   ├── demo.py               # 生成端到端演示视频（需 ultralytics）
│   └── underwater_demo.mp4   # 30 秒对比视频
├── tools/
│   ├── onnx_latency.py       # ONNX 单张延迟测速（onnxruntime）
│   └── eval_noref.py         # 可选：NIQE / BRISQUE / MUSIQ（需 pyiqa）
├── docs/
│   ├── protocol.md           # 指标口径 · 数据集划分 · 协议 A/B 定义 · 局限
│   └── figs/
│       ├── qual_compare_uieb.png
│       └── noref_rank_flip_uieb890.png  # 7 把尺子名次热图
```

---

## 5. 指标口径（写论文照抄）

- **PSNR / SSIM**：`skimage`，图归一化到 [0,1]，`data_range=1.0`；SSIM 用 `channel_axis=-1`。
- **UIQM**：FUnIE-GAN 官方 `Evaluation/uqim_utils.py` 的公式（UICM / UISM / UIConM），向量化实现；**默认按原图分辨率算**，要与官方表对齐传 `uiqm(img, resize=(256,256))`。
- **UCIQE**：JOU-UIP/UCIQE 官方 Python 版（`cv2 RGB2LAB`，8-bit），系数 c1=0.4680 / c2=0.2745 / c3=0.2576。
- **延迟**：单张端到端 wall-clock，RTX 5070 Ti，含模型前处理；不同方法的测法在各次实验里略有差异（见 CSV 的 `note` 列）。

---

## 6. 基准 / 权重来源

- UIEB — Li et al., *An Underwater Image Enhancement Benchmark Dataset and Beyond*, IEEE TIP 2020
- URPC2020 — 大连水下机器人目标抓取大赛 2020 数据集
- FUnIE-GAN — Islam et al., IEEE RA-L 2020
- UWB — Ancuti et al., IEEE TIP 2018
- UDCP — Drews et al., WACV 2015
- Water-Net — Li et al., IEEE TIP 2020
- Ucolor — Li et al., IEEE TIP 2021
- Retinexformer — Cai et al., ICCV 2023
- Semi-UIR — Huang et al., CVPR 2024
- YOLOv8 — Ultralytics

---

## 7. 已知局限 / 下一步

- [ ] UIEB 官方 split（712/89/89）尚未接入，目前是全量 890 对平均
- [ ] 检测缺置信区间：三规模五配方三 seed 已齐（n/s/m 各 5 配方 × 3 seed = 45/45；clean 三 seed 极差 n 0.16–0.57、s 0.17–1.10、m 0.20–0.28 pp），但只报了种子极差与样本 sd（n=3），没有正式置信区间（需更多 seed 或 bootstrap）
- [ ] 延迟是「参考机单次测量」，没做 100 次重复取分位
- [ ] 只有增强→检测，还没接分割 / 分类下游
- [x] ONNX 导出（opset 17）+ onnxruntime CPU 延迟已入仓（2.4 节 / `results/onnx_latency_yolov8s.csv`）
- [ ] TensorRT / Jetson 边缘端 FPS 尚未测

## License

MIT — 见 [LICENSE](LICENSE)。