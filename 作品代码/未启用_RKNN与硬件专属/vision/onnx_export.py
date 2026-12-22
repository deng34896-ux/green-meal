from ultralytics import YOLO
torch_model = YOLO("label10b16/train5/weights/best.pt")
onnx_file = torch_model.export(format="onnx", imgsz=640, opset=12, dynamic=False)

