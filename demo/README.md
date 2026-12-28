# demo/

`demo.py` 生成一段 30 秒的端到端对比视频：

- 片头 3s：项目名 + 协议说明
- 每张样例 4s（默认 6 张）：**左 = 原图 → 检测框；右 = CLAHE(LAB-L) → 同一个检测框模型**
- 片尾 3s：协议 A/B 的关键数字

## 需要的环境

- `ultralytics`（YOLOv8）、`opencv-python`、`imageio-ffmpeg`
- 一个检测器权重（本仓库不附带；用 URPC2020 训练得到的 `best.pt`）

## 运行

```bash
python demo/demo.py \
  --weights E:/Train/models/T003/runs/E001/weights/best.pt \
  --images  E:/Train/datasets/URPC2020/yolo/images/val \
  --out     demo/underwater_demo.mp4 \
  --n 6 --conf 0.25
```

筛选逻辑：只保留「原图检出 ≥2 个框、增强后检出 ≥1 个框、原图 ≤10 个框」的样例，随机种子固定为 0，保证可复现。
左右两栏的图像都缩到 640×480 之后再做检测，**检测器、输入尺寸完全相同，唯一变量是输入图像**。

图片本身不放进仓库（URPC2020 数据集有各自的使用条款），仓库里只放生成好的视频。
