"""集中管理项目路径与默认配置。

所有路径都基于本文件所在位置推导，不依赖当前工作目录，
也不依赖某台具体电脑上的绝对路径（如历史上的 C:\\Users\\dengy\\...）。
"""

import os

# 作品代码/ -> 作品主文件夹/
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Qwen2.5-0.5B-Instruct 模型目录，可用环境变量 QWEN_MODEL_PATH 覆盖
QWEN_MODEL_PATH = os.environ.get(
    'QWEN_MODEL_PATH',
    os.path.join(PROJECT_ROOT, 'models', 'Qwen2.5-0.5B-Instruct'),
)

# 食材库（每行一个食材）
INGREDIENTS_FILE = os.path.join(PROJECT_ROOT, '数据', 'ingredients', 'ingredients.txt')

# 按月份划分的时令果蔬表
SEASONAL_FILE = os.path.join(PROJECT_ROOT, '数据', 'ingredients', 'seasonal_veggies.json')

# 视觉识别模型
ONNX_MODEL_PATH = os.path.join(PROJECT_ROOT, '作品部署', 'models', 'best.onnx')
PT_MODEL_PATH = os.path.join(PROJECT_ROOT, '作品部署', 'models', 'best.pt')

# 数据集样例图片目录
SAMPLES_DIR = os.path.join(PROJECT_ROOT, '数据', 'samples')

# 视觉模型类别（顺序与训练时 data/dataset.yaml 一致，共 10 类）
CLASS_NAMES = [
    'apple_good', 'pineapple_ripe', 'snow_pear', 'pineapple_unripe',
    'apple_chuangjia', 'banana_ripe', 'apple_best', 'banana_unripe',
    'bergamot_pear', 'apple_suoguo',
]
NUM_CLASSES = len(CLASS_NAMES)
