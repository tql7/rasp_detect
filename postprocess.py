"""
Post-processing for YOLOv8's raw output.

We only need a few of the classes in coco's labels, the rest can be discarded 

steps:
  1. decode(): filter by confidence and convert box format.
  2. nms():    "non-maximum suppression" -- collapse overlapping duplicates
               down to one box per object.
"""
import numpy as np


# COCO is the dataset YOLOv8 was pretrained on; these are its 80 class labels
# in the exact order the model's output channels correspond to. So if a
# detection's class id is 2, it's a "car". Don't reorder this list.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# The COCO class ids that matter for street-level driving. Used by detect.py's
# --street-only flag to throw away detections of e.g. "teddy bear" or "toaster"
# so we don't waste cycles drawing them.
#   0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck,
#   9=traffic light, 11=stop sign
STREET_CLASSES = {0, 1, 2, 3, 5, 7, 9, 11}


def decode(raw, conf_thresh, class_filter=None):
    """
    Convert YOLOv8's raw output tensor into (boxes, scores, class_ids).

    raw shape is (1, 84, N) where:
      - 1   = batch size (always 1 for us)
      - 84  = 4 box coordinates + 80 class scores
      - N   = number of candidate detections (e.g. 2100 for 320x320 input)

    The 4 box numbers are (center_x, center_y, width, height) in pixel
    coordinates of the letterboxed input. The 80 class numbers are
    probabilities (0..1, already sigmoided by the model).
    """
    # Drop the leading batch dimension if present: (1, 84, N) -> (84, N).
    if raw.ndim == 3:
        raw = raw[0]

    # Transpose so each row is one detection: (84, N) -> (N, 84).
    # Easier to reason about row-by-row.
    raw = raw.T

    # Split the 84 columns into the box part (first 4) and class part (last 80).
    boxes_xywh = raw[:, :4]
    scores = raw[:, 4:]

    # For each detection, pick the single most likely class and its probability.
    # (We're doing standard "one class per box" detection here, not multi-label.)
    cls_ids = scores.argmax(axis=1)
    cls_scores = scores.max(axis=1)

    # Drop low-confidence detections. This kills the vast majority of the N
    # candidates
    keep = cls_scores > conf_thresh

    # Optionally also drop detections of classes we don't care about.
    if class_filter is not None:
        keep &= np.isin(cls_ids, list(class_filter))

    boxes_xywh = boxes_xywh[keep]
    cls_ids = cls_ids[keep]
    cls_scores = cls_scores[keep]

    # Convert center-x/y/w/h to corner coordinates (x1, y1, x2, y2). NMS and
    # OpenCV's drawing functions both want corners, not centers.
    xy = boxes_xywh[:, :2]       # center points
    wh = boxes_xywh[:, 2:]       # widths and heights
    xyxy = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1)
    return xyxy, cls_scores, cls_ids


def nms(boxes, scores, iou_thresh=0.45):
    """
    Non-Maximum Suppression to keep only the bounding box w/ the highest 
    prob 

    The model often fires 3-5 nearly-identical boxes for the same real object.
    NMS keeps only the highest-scoring one and discards anything that overlaps
    it heavily. Overlap is measured by IoU (Intersection over Union):
    the area of the overlap divided by the area of the combined region. IoU
    is 0 for non-overlapping boxes and 1 for identical boxes.

    Returns a list of indices into `boxes` to keep.
    """
    if len(boxes) == 0:
        return []

    # Pull out each corner as its own array so we can do vectorized math.
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    # Process detections from highest score to lowest.
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        # Greedily keep the highest-scoring remaining box...
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        # ...then compute its IoU against every other remaining box.
        # The intersection rectangle is bounded by the inner edges of the two.
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        # clip negatives to 0 -- means "no overlap at all"
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

        # Throw away anything that overlaps the kept box too much; whatever
        # remains is a candidate for the next iteration of the while loop.
        order = order[1:][iou <= iou_thresh]

    return keep
