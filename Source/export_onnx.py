from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import onnx
from ultralytics import YOLO

root = Path(__file__).resolve().parents[1]
with TemporaryDirectory() as temp:
    weights = Path(temp) / 'best.pt'
    copyfile(root / 'best.pt', weights)
    model = YOLO(str(weights))
    expected = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    assert list(model.names.values()) == expected
    file = model.export(format='onnx', imgsz=640, batch=1, device='cpu',
                        dynamic=False, simplify=False, opset=17, nms=None, max_det=100)
    graph = onnx.load(file)
    onnx.checker.check_model(graph, full_check=True)
    assert [d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim] == [1, 10, 8400]
    target = root / 'exported.onnx'
    with target.open('xb') as out:
        out.write(Path(file).read_bytes())
    print(target)
