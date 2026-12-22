import os
import urllib
import traceback
import time
import sys
import argparse
import numpy as np
import cv2

import onnxruntime
BOX_THRESH = 0.5  # 0.5
NMS_THRESH = 0.6  # 0.6


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def xywh2xyxy(x):
    # Convert [x, y, w, h] to [x1, y1, x2, y2]
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y


def xyxy2nms(xyxy):
    # Convert [x1, y1, x2, y2] to [x, y, w, h]
    nms = np.zeros_like(xyxy)
    nms[:, 0] = (xyxy[:, 2] + xyxy[:, 0]) / 2  # x center
    nms[:, 1] = (xyxy[:, 3] + xyxy[:, 1]) / 2  # y center
    nms[:, 2] = xyxy[:, 2] - xyxy[:, 0]  # width
    nms[:, 3] = xyxy[:, 3] - xyxy[:, 1]  # height
    return nms


def process(input, mask, anchors, img_size):
    anchors = [anchors[i] for i in mask]
    grid_h, grid_w = map(int, input.shape[0:2])

    box_confidence = sigmoid(input[..., 4])
    box_confidence = np.expand_dims(box_confidence, axis=-1)

    box_class_probs = sigmoid(input[..., 5:])

    box_xy = sigmoid(input[..., :2]) * 2 - 0.5

    col = np.tile(np.arange(0, grid_w), grid_w).reshape(-1, grid_w)
    row = np.tile(np.arange(0, grid_h).reshape(-1, 1), grid_h)
    col = col.reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    row = row.reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    grid = np.concatenate((col, row), axis=-1)
    box_xy += grid
    box_xy *= int(img_size / grid_h)

    box_wh = pow(sigmoid(input[..., 2:4]) * 2, 2)
    box_wh = box_wh * anchors

    box = np.concatenate((box_xy, box_wh), axis=-1)

    return box, box_confidence, box_class_probs


def filter_boxes(boxes, box_confidences, box_class_probs):
    """Filter boxes with box threshold. It's a bit different with origin yolov5 post process!

    # Arguments
        boxes: ndarray, boxes of objects.
        box_confidences: ndarray, confidences of objects.
        box_class_probs: ndarray, class_probs of objects.

    # Returns
        boxes: ndarray, filtered boxes.
        classes: ndarray, classes for boxes.
        scores: ndarray, scores for boxes.
    """
    box_classes = np.argmax(box_class_probs, axis=-1)
    box_class_scores = np.max(box_class_probs, axis=-1)
    pos = np.where(box_confidences[..., 0] >= BOX_THRESH)

    boxes = boxes[pos]
    classes = box_classes[pos]
    scores = box_class_scores[pos]

    return boxes, classes, scores


def nms_boxes(boxes, scores):
    """Suppress non-maximal boxes.

    # Arguments
        boxes: ndarray, boxes of objects.
        scores: ndarray, scores of objects.

    # Returns
        keep: ndarray, index of effective boxes.
    """
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep


def yolov5_post_process(input_data, img_size):
    masks = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    anchors = [[10, 13], [16, 30], [33, 23], [30, 61], [62, 45],
               [59, 119], [116, 90], [156, 198], [373, 326]]

    boxes, classes, scores = [], [], []
    for input, mask in zip(input_data, masks):
        b, c, s = process(input, mask, anchors, img_size)
        b, c, s = filter_boxes(b, c, s)
        boxes.append(b)
        classes.append(c)
        scores.append(s)

    boxes = np.concatenate(boxes)
    boxes = xywh2xyxy(boxes)
    classes = np.concatenate(classes)
    scores = np.concatenate(scores)

    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]

        keep = nms_boxes(b, s)

        nboxes.append(b[keep])
        nclasses.append(c[keep])
        nscores.append(s[keep])

    if not nclasses and not nscores:
        return None, None, None

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, classes, scores


def draw(image, boxes, scores, classes, dw, dh, r, label_names):
    """Draw the boxes on the image.

    # Argument:
        image: original image.
        boxes: ndarray, boxes of objects.
        classes: ndarray, classes of objects.
        scores: ndarray, scores of objects.
        all_classes: all classes name.
    """
    s = ''
    for box, score, cl in zip(boxes, scores, classes):
        top, left, right, bottom = box
        # print('class: {}, score: {}'.format(CLASSES[cl], score))
        s = s + ',' + label_names[cl] + ','
        # 转换为原始图片中的坐标
        top = (top - dw) / r[0]
        left = (left - dh) / r[0]
        right = (right - dw) / r[0]
        bottom = (bottom - dh) / r[0]
        # print('box coordinate left,top,right,down: [{}, {}, {}, {}]'.format(top, left, right, bottom))
        s = s + '{},{},{},{}'.format(top, left, right, bottom)

        top = int(top)
        left = int(left)
        right = int(right)
        bottom = int(bottom)

        cv2.rectangle(image, (top, left), (right, bottom), (255, 0, 0), 2)
        cv2.putText(image, '{0} {1:.2f}'.format(label_names[cl], score),
                    (top, left - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2)
    return s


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


# def post_process(outputs):
#     input0_data = outputs[0]
#     input1_data = outputs[1]
#     input2_data = outputs[2]
#
#     input0_data = input0_data.reshape([3, -1] + list(input0_data.shape[-2:]))
#     input1_data = input1_data.reshape([3, -1] + list(input1_data.shape[-2:]))
#     input2_data = input2_data.reshape([3, -1] + list(input2_data.shape[-2:]))
#
#     input_data = list()
#     input_data.append(np.transpose(input0_data, (2, 3, 0, 1)))
#     input_data.append(np.transpose(input1_data, (2, 3, 0, 1)))
#     input_data.append(np.transpose(input2_data, (2, 3, 0, 1)))
#     return input_data


def make_anchors(feats: np.ndarray, strides, grid_cell_offset=0.5):
    """Generate anchors from features."""
    anchor_points, stride_tensor = [], []
    assert feats is not None
    dtype = feats[0].dtype
    for i, stride in enumerate(strides):
        _, _, h, w = feats[i].shape
        sx = np.arange(w, dtype=dtype) + grid_cell_offset  # shift x
        sy = np.arange(h, dtype=dtype) + grid_cell_offset  # shift y
        sx, sy = np.meshgrid(sx, sy)
        anchor_points.append(np.stack((sx, sy), -1).reshape(-1, 2))
        stride_tensor.append(np.full((h * w, 1), stride, dtype=dtype))
    return np.concatenate(anchor_points), np.concatenate(stride_tensor)


def dist2bbox(distance: np.ndarray, anchor_points, xywh=True, dim=-1):
    """Transform distance(ltrb) to box(xywh or xyxy)."""
    lt, rb = np.array_split(distance, 2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return np.concatenate((c_xy, wh), dim)  # xywh bbox
    return np.concatenate((x1y1, x2y2), dim)  # xyxy bbox


def softmax(x, axis=-1):
    # 计算指数
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    # 计算分母
    sum_exp_x = np.sum(exp_x, axis=axis, keepdims=True)
    # 计算 softmax
    softmax_x = exp_x / sum_exp_x
    return softmax_x


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def dfl(x: np.ndarray):
    c1 = 16
    b, c, a = x.shape
    conv = np.arange(0, c1, dtype=np.float32)
    conv = conv.reshape(1, 16, 1, 1)

    softmax_x = softmax(x.reshape(b, 4, c1, a).transpose(0, 2, 1, 3), 1)
    return np.sum(softmax_x * conv, 1, keepdims=True).reshape(b, 4, a)


def yolov8_head(x, anchors, nc):  # prediction head
    strides = [8, 16, 32]  # P3, P4, P5 strides
    shape = x[0].shape
    reg_max = 16
    no = nc + reg_max * 4  # number of outputs per anchor
    anchors, strides = (x.transpose(1, 0) for x in make_anchors(x, strides, 0.5))
    x_cat = np.concatenate([xi.reshape(shape[0], no, -1) for xi in x], 2)
    box, cls = np.split(x_cat, (reg_max * 4,), 1)
    dbox = dist2bbox(dfl(box), anchors[np.newaxis, :], xywh=True, dim=1) * strides
    y = np.concatenate((dbox, sigmoid(cls)), 1)

    return y


def yolov8_postprocess(prediction: np.ndarray,
                       conf_thres=0.25,
                       iou_thres=0.45,
                       classes=None,
                       agnostic=False,
                       multi_label=False,
                       labels=(),
                       max_det=300,
                       nc=0,  # number of classes (optional)
                       max_time_img=0.05,
                       max_nms=30000,
                       max_wh=7680, ):
    assert 0 <= conf_thres <= 1, f'Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0'
    assert 0 <= iou_thres <= 1, f'Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0'
    if isinstance(prediction, (list, tuple)):  # YOLOv8 model in validation model, output = (inference_out, loss_out)
        prediction = prediction[0]  # select only inference output

    bs = prediction.shape[0]  # batch size
    nc = nc or (prediction.shape[1] - 4)  # number of classes
    nm = prediction.shape[1] - nc - 4
    mi = 4 + nc  # mask start index

    xc = np.amax(prediction[:, 4:mi], 1) > conf_thres  # scores per image

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    time_limit = 0.5 + max_time_img * bs  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)
    merge = False  # use merge-NMS

    t = time.time()
    output = [np.zeros((0, 6 + nm))] * bs
    for xi, x in enumerate(prediction):  # image index, image inference
        # Apply constraints

        # x[((x[:, 2:4] < min_wh) | (x[:, 2:4] > max_wh)).any(1), 4] = 0  # width-height
        x = x.transpose(1, 0)[xc[xi]]  # confidence


        # If none remain process next image
        if not x.shape[0]:
            continue

        # Detections matrix nx6 (xyxy, conf, cls)
        box, cls, mask = np.split(x, (4, nc + 4,), 1)
        box = xywh2xyxy(box)  # center_x, center_y, width, height) to (x1, y1, x2, y2)
        if multi_label:
            i, j = (cls > conf_thres).nonzero(as_tuple=False).T
            x = np.concatenate((box[i], x[i, 4 + j, None], j[:, None].float(), mask[i]), 1)
        else:  # best class only
            conf = cls.max(1, keepdims=True)
            # j = np.argmax(cls, 1, keepdims=True)
            j = np.argmax(cls, axis=1)  # 沿着第二维寻找最大值的索引
            j = np.expand_dims(j, axis=1)


            x = np.concatenate((box, conf, j.astype(float), mask), 1)[np.squeeze(conf > conf_thres)]
            if x.shape[1]==1:
                # print(x.shape)
                x = x.squeeze(1)
            # print(x.shape)
            # print(conf > conf_thres)
        # Apply finite constraint
        # if not torch.isfinite(x).all():
        #     x = x[torch.isfinite(x).all(1)]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        x = x[x[:, 4].argsort()[::-1][:max_nms]]  # sort by confidence and remove excess boxes

        # Batched NMS
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes，如果是agnostic，那么就是0，否则就是max_wh，为了对每种类别的框进行NMS
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        # i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
        boxes = xyxy2nms(boxes)
        i = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), conf_thres,
                             iou_thres).flatten()

        i = i[:max_det]  # limit detections

        output[xi] = x[i]
        ab=output[xi]

        # if (time.time() - t) > time_limit:
        #     break  # time limit exceeded

    return output



# ---------------------------------------------------------------------------
# 类别名称（与 best.onnx / best.pt 训练时 data/dataset.yaml 顺序一致，共 10 类）
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    'apple_good', 'pineapple_ripe', 'snow_pear', 'pineapple_unripe',
    'apple_chuangjia', 'banana_ripe', 'apple_best', 'banana_unripe',
    'bergamot_pear', 'apple_suoguo',
]
NUM_CLASSES = len(CLASS_NAMES)

# 路径全部相对项目根目录（作品主文件夹）解析，不再依赖当前工作目录
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DEFAULT_MODEL = os.path.join(_PROJECT_ROOT, '作品部署', 'models', 'best.onnx')
DEFAULT_IMAGE = os.path.join(_PROJECT_ROOT, '数据', 'samples', 'Golden-Delicious_002.jpg')


def load_image(path):
    """支持中文路径的图片读取。"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(path, image):
    """支持中文路径的图片保存。"""
    ext = os.path.splitext(path)[1] or '.jpg'
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError('图片编码失败: %s' % path)
    buf.tofile(path)


def main():
    parser = argparse.ArgumentParser(description='绿膳精灵 - 边缘端食材图片识别（ONNX Runtime）')
    parser.add_argument('--image', '-i', default=DEFAULT_IMAGE, help='输入图片路径，默认使用 data/samples 中的示例图')
    parser.add_argument('--model', '-m', default=DEFAULT_MODEL, help='ONNX 模型路径')
    parser.add_argument('--conf', type=float, default=0.5, help='置信度阈值（默认 0.5）')
    parser.add_argument('--iou', type=float, default=0.6, help='NMS IoU 阈值（默认 0.6）')
    parser.add_argument('--output', '-o', default='', help='标注结果图片保存路径（可选）')
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print('[错误] 图片不存在: %s' % args.image)
        sys.exit(1)
    if not os.path.exists(args.model):
        print('[错误] 模型不存在: %s' % args.model)
        sys.exit(1)

    frame = load_image(args.image)
    if frame is None:
        print('[错误] 图片读取失败: %s' % args.image)
        sys.exit(1)

    print('[信息] 图片: %s' % args.image)
    print('[信息] 模型: %s' % args.model)

    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    model = onnxruntime.InferenceSession(args.model, sess_options, providers=['CPUExecutionProvider'])
    input_name = model.get_inputs()[0].name

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image, ratio, (dw, dh) = letterbox(image, new_shape=(640, 640))
    image = image.transpose(2, 0, 1)
    image = image.copy().astype('float32') / 255.0
    image = image[np.newaxis, :]

    t1 = time.time()
    outputs = model.run(None, {input_name: image})
    t2 = time.time()
    print('[信息] 推理耗时 %.1f ms（CPU，约 %.1f FPS）' % ((t2 - t1) * 1000, 1 / max(t2 - t1, 1e-6)))

    outputs = yolov8_head(outputs, anchors=None, nc=NUM_CLASSES)
    outputs = yolov8_postprocess(outputs, conf_thres=args.conf, iou_thres=args.iou, classes=None,
                                 agnostic=False, multi_label=False, labels=(), max_det=300,
                                 nc=NUM_CLASSES, max_time_img=0.05, max_nms=30000, max_wh=7680)
    result = outputs[0]

    annotated = frame.copy()
    if len(result) == 0:
        print('[结果] 未检测到目标（可尝试降低 --conf，例如 --conf 0.25）')
    else:
        print('[结果] 共检测到 %d 个目标：' % len(result))
        for row in result:
            # 把 letterbox 坐标系下的框映射回原图坐标
            x1, y1, x2, y2 = [(row[i] - (dw if i % 2 == 0 else dh)) / ratio[0] for i in range(4)]
            x1 = max(0, min(int(x1), annotated.shape[1] - 1))
            y1 = max(0, min(int(y1), annotated.shape[0] - 1))
            x2 = max(0, min(int(x2), annotated.shape[1] - 1))
            y2 = max(0, min(int(y2), annotated.shape[0] - 1))
            score = float(row[4])
            cls_id = int(row[5])
            name = CLASS_NAMES[cls_id] if 0 <= cls_id < NUM_CLASSES else 'cls_%d' % cls_id
            print('  - %-18s conf=%.3f  bbox=(%d, %d, %d, %d)' % (name, score, x1, y1, x2, y2))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated, '%s %.2f' % (name, score), (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if args.output:
        save_image(args.output, annotated)
        print('[信息] 标注结果已保存: %s' % args.output)

    return len(result)


if __name__ == '__main__':
    main()
