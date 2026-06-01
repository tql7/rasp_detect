"""
Quantization script by calibrating model on coco 

steps: 
  1. Loads a pretrained YOLOv8 model (yolov8n.pt = "nano", the smallest one).
  2. Exports it to NCNN format, which is Tencent's ARM-optimized inference library.
  3. Quantizes the weights from FP32 (32-bit floats) down to INT8 (8-bit ints).

We're using INT8 b/c the model gets ~4x smaller and ~2-3x faster on the Pi's CPU, at the
cost of a small accuracy drop. INT8 inference needs a calibration pass that
runs a handful of real images through the FP32 model to learn the right
quantization ranges for each layer, which is what the --data argument is for.

Output is a directory like `yolov8n_ncnn_model/` containing model.ncnn.param
(the network architecture) and model.ncnn.bin (the quantized weights).
"""
import argparse

from ultralytics import YOLO


def main():
    """
    set up arguments and calibration dataset 
    """
    p = argparse.ArgumentParser()
    # Which pretrained checkpoint to start from. yolov8n is the smallest;
    # yolov8s/m/l/x are progressively larger and slower.
    p.add_argument("--weights", default="yolov8n.pt")

    # Input resolution the exported model will expect. Smaller = faster but
    # worse at detecting tiny/distant objects. 320 is a good Pi 4 sweet spot.
    p.add_argument("--imgsz", type=int, default=320)

    # Calibration dataset. coco128 is a tiny 128-image subset of COCO that
    # is in the Ultralytics lib 
    p.add_argument(
        "--data",
        default="coco128.yaml",
        help="calibration dataset yaml; coco128 is auto-downloaded by ultralytics",
    )
    args = p.parse_args()

    model = YOLO(args.weights)

    # Ultralytics handles the whole pipeline: PyTorch -> ONNX -> PNNX -> NCNN,
    # plus the INT8 calibration pass. The first run may take a few minutes
    # because it has to download PNNX and the calibration images.
    out = model.export(
        format="ncnn",
        int8=True,
        imgsz=args.imgsz,
        data=args.data,
    )
    print(f"Exported INT8 NCNN model to: {out}")
    print("Copy this directory to the Pi and pass it to detect.py via --model.")


if __name__ == "__main__":
    main()
