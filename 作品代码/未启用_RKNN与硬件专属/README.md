# 未启用模块（需 RKNN NPU 硬件或旧版 Python 环境）

本目录下的代码**未随主仓库运行验证**，保留用于说明原作品的完整设计。主流程可演示的部分在 `作品代码/edge/`、`作品代码/cli/`、`作品代码/server/`、`作品代码/client/`。

## gui/

PyQt5 桌面端源码（`main_window.py`）。无法运行的原因：

- 依赖的界面文件 `signin.ui`、`mainui.ui` 已丢失；
- 依赖的 `lib/yolov5_rknn_detect.py`、`lib/yolov8detect.py`、`lib/serialServer.py` 已丢失；
- 依赖 `from rknn.api import RKNN` 与 `zuishuoguo.rknn` 模型（本机没有）；
- 写死了串口 `COM3`（CH340）与 HX711 称重硬件。

## vision/

ONNX 导出 / 量化 / RKNN 转换的阶段性脚本。无法运行的原因：

- `export_rknn.py`、`export_rknn_pc.py` 需要 `rknn-toolkit 1.7.5`，官方只有 **Python 3.6 x86_64** 的 wheel；
- `onnx_export.py` 里写死了另一套训练目录路径，且模型文件已不在。

部署好的模型在 `作品部署/models/`：`best.onnx`（本机可用）、`best_yolo11.rknn` / `best_yolo11_noatt.rknn`（板端用）。
