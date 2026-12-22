# 🥗 绿膳精灵 — 基于边缘计算的膳食营养搭配系统

> 中国大学生计算机设计大赛 参赛作品（人工智能挑战赛 / 实践赛）
> 边缘计算 + YOLO11 视觉识别 + 本地 Qwen2.5 大模型营养师

系统流程：**摄像头/图片 → 边缘端 ONNX 模型识别水果品类与品质 → 结合用户 BMI 与饮食偏好 → 本地 Qwen2.5-0.5B-Instruct 生成个性化菜谱**。
原 RK3588 边缘板方案还包含 HX711 称重传感器、SQLite 食材库存与 PyQt5 界面（见文末"未随仓库运行的部分"）。

> **一键演示**：`python 演示/run_demo.py all`（图片识别 / 营养师 CLI / 服务端对话），说明与已生成结果见 [`演示/演示指南.md`](演示/演示指南.md)。

---

## ✅ 本机实测可运行的功能

| 模块 | 入口 | 状态 |
|---|---|---|
| 图片食材识别（ONNX Runtime，CPU） | `作品代码/edge/edge_image.py` | ✅ 实测通过，单张约 20 ms |
| 视频/摄像头实时识别 | `作品代码/edge/edge_app.py` | ✅ 实测通过（演示视频 4102 帧全程处理） |
| 命令行营养师（基础版） | `作品代码/cli/nutrition_assistant.py` | ✅ 实测通过（Qwen2.5-0.5B，CPU 约 15 token/s） |
| 命令行营养师（BMI 版） | `作品代码/cli/nutrition_assistant_v2.py` | ✅ 实测通过 |
| TCP 服务端 / 客户端 | `作品代码/server/server.py`、`client/client.py` | ✅ 实测通过 |
| PyQt5 桌面端 | `作品代码/未启用_RKNN与硬件专属/gui/main_window.py` | ❌ 缺少 `.ui` 与 `lib/` 依赖，暂不可运行 |

---

## 🚀 快速开始

环境要求：Python 3.10+（本机在 Windows + Python 3.13 验证），无需 GPU。

```bash
pip install -r requirements.txt
```

### 1️⃣ 图片食材识别（最快，装完依赖即可跑）

```bash
# 默认使用 数据/samples 中的示例图与 作品部署/models/best.onnx
python 作品代码/edge/edge_image.py

# 指定图片 / 阈值 / 输出标注图
python 作品代码/edge/edge_image.py -i 数据/samples/Golden-Delicious_002.jpg --conf 0.5 -o result.jpg
```

实测输出示例：

```
[信息] 推理耗时 20.5 ms（CPU，约 48.9 FPS）
[结果] 共检测到 4 个目标：
  - bergamot_pear      conf=0.711  bbox=(164, 200, 226, 264)
  ...
```

### 2️⃣ 视频 / 摄像头实时识别

```bash
# 摄像头（需要带 GUI 的 opencv-python，按 q 退出）
python 作品代码/edge/edge_app.py --source 0

# 离线处理视频：不弹窗，直接输出标注后的视频
python 作品代码/edge/edge_app.py --source 作品演示/作品演示视频.mp4 --no-display --save out.mp4
```

### 3️⃣ AI 营养师（需先下载约 1GB 的 Qwen2.5-0.5B-Instruct）

```bash
# 下载到 作品主文件夹/models/Qwen2.5-0.5B-Instruct（ModelScope，国内网络可用）
python scripts/download_model.py
# 若可访问 HuggingFace：python scripts/download_model.py --hf

# 基础版命令行营养师
python 作品代码/cli/nutrition_assistant.py

# BMI 版（输入 BMI，如 22，按健康状态调整推荐策略）
python 作品代码/cli/nutrition_assistant_v2.py
```

### 4️⃣ TCP 服务端 / 客户端

```bash
# 终端 1：启动服务端（默认监听 127.0.0.1:8080）
python 作品代码/server/server.py

# 终端 2：启动客户端
python 作品代码/client/client.py
```

跨机器访问时设置环境变量：服务端 `SERVER_HOST=0.0.0.0`，客户端 `SERVER_HOST=<服务器IP>`；端口用 `SERVER_PORT`。

客户端指令：`偏好 低糖、高纤维` / `限制 无乳制品` / `UPDATE:番茄,土豆`（当前会话内扩充食材库，不改动项目自带数据文件）/ 直接输入食材名触发新推荐 / `exit` 退出。连接建立后服务端会先推一份推荐；`UPDATE` 的食材库修改只保存在内存中。

### 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `QWEN_MODEL_PATH` | `作品主文件夹/models/Qwen2.5-0.5B-Instruct` | 本地 Qwen 模型目录 |
| `SERVER_HOST` | 服务端 `127.0.0.1` / 客户端 `127.0.0.1` | 监听或连接的地址 |
| `SERVER_PORT` | `8080` | 监听或连接的端口 |
| `MAX_NEW_TOKENS` | `900` | 服务端单次回复的最大生成 token 数 |

所有默认路径由 `作品代码/config.py` 基于文件位置推导，**不再包含任何 `C:\Users\dengy\...` 这类硬编码路径**。

---

## 📁 项目结构

```
作品主文件夹/
├── 作品代码/
│   ├── config.py                 # 统一路径与类别配置
│   ├── edge/                     # 边缘端图片/视频识别（ONNX Runtime）
│   ├── cli/                      # 命令行营养师（基础版 + BMI 版）
│   ├── server/ 、client/         # TCP Socket 远程服务
│   └── 未启用_RKNN与硬件专属/     # 不可在本机运行的模块
│       ├── gui/                  # PyQt5 桌面端源码（缺 .ui 与 lib/）
│       └── vision/               # ONNX 导出 / 量化 / RKNN 转换脚本（需 Python 3.6 + rknn-toolkit）
├── 作品部署/
│   ├── models/                   # best.onnx、best.pt、best_yolo11*.rknn
│   │   └── legacy/               # 历史遗留的 2 类（apple/meat）旧权重
│   └── rknn_toolkit/             # RKNN 算子支持表与说明
├── 数据/
│   ├── ingredients/              # 食材库、时令果蔬表
│   ├── training/                 # 训练数据清单与 JSON 数据集
│   └── samples/                  # 示例图片（15 张）
├── 训练结果/                     # 训练曲线、混淆矩阵、results.csv 等
├── 作品文档/                     # 设计文档、说明文档、报名表等 PDF
├── 作品演示/                     # 演示视频、PPT、截图（mp4/pptx 不纳入 git）
├── 演示/                         # ✅ 可演示部分一键脚本、素材与实测结果
│   ├── run_demo.py               # python 演示/run_demo.py all
│   ├── 演示指南.md
│   ├── 素材/                     # 3 张演示图片
│   └── 输出/                     # 已生成：识别标注图、识别日志、菜谱、服务端对话
├── scripts/download_model.py     # 下载 Qwen2.5-0.5B-Instruct
├── requirements.txt
└── models/                       # 运行时下载的大模型（不纳入 git）
```

---

## 🧠 模型说明

- 识别模型：**YOLO11n**，10 类水果品类/成熟度/外观品质：
  `apple_good, pineapple_ripe, snow_pear, pineapple_unripe, apple_chuangjia, banana_ripe, apple_best, banana_unripe, bergamot_pear, apple_suoguo`
- `作品部署/models/best.onnx` 与 `best_yolo11.rknn` 均为该 10 类模型（本仓库已把 `best.pt` 也对齐为同一 10 类权重）。
- `作品部署/models/legacy/best_2cls_apple_meat.pt` 是历史上混入的 2 类（apple / meat）权重，与 onnx/rknn 不一致，仅留作记录。
- 营养师模型：**Qwen2.5-0.5B-Instruct**，默认用 CPU 推理（有 CUDA 版 PyTorch 时自动用 GPU）。

> 说明：README 早期版本写的"识别 9 类常见食材（苹果、蓝莓……）"与最终权重不符，已按实际类别更正。

## 📌 未随仓库运行的部分

- **PyQt5 GUI**：`未启用_RKNN与硬件专属/gui/main_window.py` 依赖的 `signin.ui`、`mainui.ui`、`lib/yolov5_rknn_detect.py`、`lib/yolov8detect.py`、`lib/serialServer.py`、`zuishuoguo.rknn` 均已丢失，且串口称重（HX711/COM3）与 RKNN NPU 推理需要真实硬件，本机无法复现。源码保留仅供查阅。
- **RKNN 工具链**：`rknn-toolkit 1.7.5` 只有 Python 3.6 x86_64 的 wheel（原资料包约 330MB，未纳入仓库）；`未启用_RKNN与硬件专属/vision/` 下的脚本需在 Python 3.6 环境运行。

## 📄 许可证

本项目仅用于学术竞赛交流，代码仅供学习参考。
