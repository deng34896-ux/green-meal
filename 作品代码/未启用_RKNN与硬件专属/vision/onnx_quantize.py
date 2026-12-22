import os
import numpy as np

import cv2
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static, QuantType, CalibrationMethod
# from onnxruntime import InferenceSession, get_available_providers
import numpy as np
# 模型路径
model_fp32 = 'best.onnx'
model_quant_static = 'beststau8.onnx'

# 数据预处理
'''
    缩放 -> 中心裁切 -> 类型转换 -> 转置 -> 归一化 -> 添加维度
'''

def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    # Resize and pad image while meeting stride-multiple constraints
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, ratio, (dw, dh)

def preprocess_image(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换为RGB
    image, ratio, (dw, dh) = letterbox(image, new_shape=(640, 640))
    # 调整图像大小
    image = image.transpose(2, 0, 1)
    image = image.copy()
    # 转换为float32并归一化到[0, 1]
    image = image.astype(np.float32) / 255.0
    image = image[np.newaxis, :]

    return image


# 用于校准的图像数据
'''
    读取图像 -> 预处理 -> 组成数据字典
'''
img_dir = 'imagesquan'
img_num = 24
datas = [
    preprocess_image(
        cv2.imread(os.path.join(img_dir, img))
    ) for img in os.listdir(img_dir)[:img_num]
]


# 数据批次读取器
def batch_reader(datas, batch_size):
    _datas = []
    length = len(datas)
    for i, data in enumerate(datas):
        if batch_size == 1:
            yield {'images': data}
        elif (i + 1) % batch_size == 0:
            _datas.append(data)
            yield {'images': np.concatenate(_datas, 0)}
            _datas = []
        elif i < length - 1:
            _datas.append(data)
        else:
            _datas.append(data)
            yield {'images': np.concatenate(_datas, 0)}


# 构建校准数据读取器
'''
    实质是一个迭代器
    get_next 方法返回一个如下样式的字典
    {
        输入 1: 数据 1, 
        ...
        输入 n: 数据 n
    }
    记录了模型的各个输入和其对应的经过预处理后的数据
'''


class DataReader(CalibrationDataReader):
    def __init__(self, datas, batch_size):
        self.datas = batch_reader(datas, batch_size)

    def get_next(self):
        return next(self.datas, None)

batch_reader(datas, 2)
# 实例化一个校准数据读取器
data_reader = DataReader(datas, 1)

# 静态量化
quantize_static(
    model_input=model_fp32,  # 输入模型
    model_output=model_quant_static,  # 输出模型
    calibration_data_reader=data_reader,  # 校准数据读取器
    quant_format=QuantFormat.QDQ,  # 量化格式 QDQ / QOperator
    activation_type=QuantType.QInt8,  # 激活类型 Int8 / UInt8
    weight_type=QuantType.QInt8,  # 参数类型 Int8 / UInt8
    calibrate_method=CalibrationMethod.MinMax,  # 数据校准方法 MinMax / Entropy / Percentile
    # optimize_model=True  # 是否优化模型
)