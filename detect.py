"""
This is ran on a Raspberry Pi 4 with a CSI camera attached.

The loop per frame: CSI camera -> letterbox to model input size -> NCNN INT8 inference
-> decode + NMS -> draw boxes -> show on screen

The model expects square input (e.g. 320x320), but the camera gives us
non-square frames (e.g. 640x480). Naively resizing would squash the aspect
ratio and hurt accuracy, so we "letterbox": resize while keeping the aspect
ratio, and pad the leftover space with gray. After detection, we undo that
padding/scaling to map boxes back to original camera pixels.
"""
import argparse
import time
from pathlib import Path

import cv2
import ncnn
import numpy as np
from picamera2 import Picamera2

from postprocess import COCO_NAMES, STREET_CLASSES, decode, nms


def letterbox(img, new_size):
    """
    Resizes camera's rectangular image to square images that 
    yolov8 expects by padding with gray pixels on the sides 

    Resize img to fit inside a (new_size, new_size) square without
    stretching it. The empty strips (top/bottom or left/right) are filled
    with neutral gray (114, the YOLO convention).

    Returns the padded image plus the info needed to undo it later:
      r  = the scale factor we applied
      left/top = how many pixels of padding on each side
    """ 
    h, w = img.shape[:2]
    # Pick the scale that makes the larger dimension exactly new_size.
    r = min(new_size  / h, new_size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # Create the gray canvas and paste the resized image centered in it.
    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    top = (new_size - nh) // 2
    left = (new_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def load_net(model_dir, num_threads):
    """Load the exported NCNN model from disk and configure it for INT8 CPU inference."""
    net = ncnn.Net()
    # The Pi 4 has no Vulkan GPU support worth using -- stick to CPU.
    net.opt.use_vulkan_compute = False
    # Tell NCNN it can use the INT8 codepaths (it's smart enough to fall back
    # to FP32 for layers that weren't quantized).
    net.opt.use_int8_inference = True
    # Use all 4 of the Pi 4's cores
    net.opt.num_threads = num_threads

    # The export step produces a directory with exactly one .param (the
    # network graph) and one .bin (the weights). Pick them up by glob.
    p = Path(model_dir)
    net.load_param(str(next(p.glob("*.param"))))
    net.load_model(str(next(p.glob("*.bin"))))
    return net


def infer(net, img_rgb, imgsz):
    """
    First converts raw images to the format ncnn expects
    
    The run one forward pass. Returns the raw output tensor as a numpy array. 
    """
    # NCNN's from_pixels reads directly from a contiguous buffer; if the
    # numpy array isn't contiguous it'll silently produce garbage.
    img_rgb = np.ascontiguousarray(img_rgb)

    # Wrap our HxWxC uint8 image as an NCNN Mat. PIXEL_RGB tells NCNN the
    # channel order so it can split into planar (CHW) internally.
    mat_in = ncnn.Mat.from_pixels(
        img_rgb, ncnn.Mat.PixelType.PIXEL_RGB, imgsz, imgsz
    )
    # YOLOv8 was trained on inputs in the [0, 1] range. NCNN doesn't divide
    # so we pass mean=0 and norm=1/255 to make it do pixel/255.
    mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1 / 255.0, 1 / 255.0, 1 / 255.0])

    # An "extractor" is one inference call. Single use; don't reuse across frames.
    ex = net.create_extractor()
    ex.input("in0", mat_in)            # "in0" and "out0" are PNNX's default names.
    _, mat_out = ex.extract("out0")
    return np.array(mat_out)


def draw(img, boxes, scores, cls_ids):
    """Draw green boxes + class labels onto `img` (modified in place)."""
    for (x1, y1, x2, y2), s, c in zip(boxes, scores, cls_ids):
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img, f"{COCO_NAMES[int(c)]} {s:.2f}",
            (x1, max(15, y1 - 5)),               # clamp so text doesn't go off-screen
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="path to yolov8n_ncnn_model dir")
    # Must match the --imgsz used at export time. Mismatch = garbage output.
    p.add_argument("--imgsz", type=int, default=320)
    # Camera capture resolution. Bigger = nicer-looking preview but slower
    # capture and more time spent in letterbox(). 640x480 is plenty for a preview.
    p.add_argument("--cam-size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    # Minimum class probability to keep a detection. Higher = fewer false
    # positives but more missed objects.
    p.add_argument("--conf", type=float, default=0.35)
    # IoU above which two boxes are treated as duplicates by NMS.
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--threads", type=int, default=4)
    # If set, only show detections of street-relevant classes (see postprocess.STREET_CLASSES).
    p.add_argument("--street-only", action="store_true")
    args = p.parse_args()

    net = load_net(args.model, args.threads)

    # Camera setup
    cam = Picamera2()
    #  picamera2's "RGB888" format actually delivers BGR pixel order
    # (it's a libcamera/v4l2 naming quirk. The name refers to memory layout,
    # not channel order). To get true RGB (which the model expects), we ask
    # for "BGR888".  
    config = cam.create_preview_configuration(
        main={"size": tuple(args.cam_size), "format": "BGR888"}
    )
    cam.configure(config)
    cam.start()

    class_filter = STREET_CLASSES if args.street_only else None

    # Exponential moving average for the displayed FPS counter -- raw per-frame
    # FPS jitters too much to read.
    fps_smooth = 0.0
    last = time.time()

    try:
        while True:
            # Grab a frame as an HxWxC numpy array in RGB order (see note above).
            frame_rgb = cam.capture_array()

            # Letterbox to the model's expected square input.
            lb, r, dx, dy = letterbox(frame_rgb, args.imgsz)

            # Run the network. raw shape is (1, 84, N).
            raw = infer(net, lb, args.imgsz)

            # Filter low-confidence + bad-class detections, convert box format.
            boxes, scores, cls_ids = decode(raw, args.conf, class_filter)

            # Collapse overlapping duplicates.
            keep = nms(boxes, scores, args.iou)
            boxes, scores, cls_ids = boxes[keep], scores[keep], cls_ids[keep]

            # Converting from letterboxed coordinates to camera coordinates. 
            # Boxes are in letterboxed-input coordinates (0..imgsz). Map them
            # back to the original camera frame so they line up with the preview:
            # subtract the padding offset, then divide out the resize scale.
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dx) / r
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dy) / r

            # OpenCV's imshow wants BGR, and we drew it in RGB. Flip channels.
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            draw(frame_bgr, boxes, scores, cls_ids)

            # FPS overlay (smoothed).
            now = time.time()
            fps = 1.0 / max(now - last, 1e-6)
            last = now
            # EMA: blend 90% old value + 10% new. First frame: use raw value.
            fps_smooth = 0.9 * fps_smooth + 0.1 * fps if fps_smooth else fps
            cv2.putText(
                frame_bgr, f"{fps_smooth:.1f} FPS",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )

            cv2.imshow("rasp_detect", frame_bgr)
            # waitKey(1) is required for OpenCV to actually paint the window;
            # it also lets us catch the 'q' keypress to quit cleanly.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always stop the camera and close windows, even on Ctrl-C, otherwise
        # the camera resource can stay locked until the next reboot.
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
