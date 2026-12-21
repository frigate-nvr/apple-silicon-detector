"""Model Utils"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


### Post Processing


def xyxy_to_xywh_for_nms(boxes: np.ndarray | list) -> np.ndarray:
    """Convert [x1, y1, x2, y2] boxes to the [x, y, width, height] format
    that cv2.dnn.NMSBoxes expects.

    Passing corner coordinates directly makes OpenCV treat x2/y2 as the box
    size, inflating every box toward the bottom-right by its distance from
    the origin, which suppresses valid detections near other objects.

    Args:
        boxes: Array-like of shape (N, 4) in corner format.

    Returns:
        Float32 array of shape (N, 4) in top-left plus size format.
    """
    boxes = np.asarray(boxes, dtype=np.float32)

    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    xywh = boxes.copy()
    xywh[:, 2] -= xywh[:, 0]
    xywh[:, 3] -= xywh[:, 1]
    return xywh


def post_process_dfine(
    tensor_output: np.ndarray, width: int, height: int
) -> np.ndarray:
    class_ids = tensor_output[0][tensor_output[2] > 0.4]
    boxes = tensor_output[1][tensor_output[2] > 0.4]
    scores = tensor_output[2][tensor_output[2] > 0.4]

    input_shape = np.array([height, width, height, width])
    boxes = np.divide(boxes, input_shape, dtype=np.float32)
    indices = cv2.dnn.NMSBoxes(
        xyxy_to_xywh_for_nms(boxes), scores, score_threshold=0.4, nms_threshold=0.4
    )
    detections = np.zeros((20, 6), np.float32)

    for i, (bbox, confidence, class_id) in enumerate(
        zip(boxes[indices], scores[indices], class_ids[indices])
    ):
        if i == 20:
            break

        detections[i] = [
            class_id,
            confidence,
            bbox[1],
            bbox[0],
            bbox[3],
            bbox[2],
        ]

    return detections


def post_process_rfdetr(tensor_output: list[np.ndarray, np.ndarray]) -> np.ndarray:
    boxes = tensor_output[0]
    raw_scores = tensor_output[1]

    # apply soft max to scores
    exp = np.exp(raw_scores - np.max(raw_scores, axis=-1, keepdims=True))
    all_scores = exp / np.sum(exp, axis=-1, keepdims=True)

    # get highest scoring class from every detection
    scores = np.max(all_scores[0, :, 1:], axis=-1)
    labels = np.argmax(all_scores[0, :, 1:], axis=-1)

    idxs = scores > 0.4
    filtered_boxes = boxes[0, idxs]
    filtered_scores = scores[idxs]
    filtered_labels = labels[idxs]

    # convert boxes from [x_center, y_center, width, height]
    x_center, y_center, w, h = (
        filtered_boxes[:, 0],
        filtered_boxes[:, 1],
        filtered_boxes[:, 2],
        filtered_boxes[:, 3],
    )
    x_min = x_center - w / 2
    y_min = y_center - h / 2
    x_max = x_center + w / 2
    y_max = y_center + h / 2
    filtered_boxes = np.stack([x_min, y_min, x_max, y_max], axis=-1)

    # apply nms
    indices = cv2.dnn.NMSBoxes(
        xyxy_to_xywh_for_nms(filtered_boxes),
        filtered_scores,
        score_threshold=0.4,
        nms_threshold=0.4,
    )
    detections = np.zeros((20, 6), np.float32)

    for i, (bbox, confidence, class_id) in enumerate(
        zip(filtered_boxes[indices], filtered_scores[indices], filtered_labels[indices])
    ):
        if i == 20:
            break

        detections[i] = [
            class_id,
            confidence,
            bbox[1],
            bbox[0],
            bbox[3],
            bbox[2],
        ]

    return detections


def __post_process_multipart_yolo(
    output_list,
    width,
    height,
):
    anchors = [
        [(12, 16), (19, 36), (40, 28)],
        [(36, 75), (76, 55), (72, 146)],
        [(142, 110), (192, 243), (459, 401)],
    ]

    stride_map = {0: 8, 1: 16, 2: 32}

    box_parts = []
    score_parts = []
    class_id_parts = []

    for i, output in enumerate(output_list):
        bs, _, ny, nx = output.shape
        stride = stride_map[i]
        anchor_sizes = np.array(anchors[i], dtype=np.float32)

        # (anchor, attribute, y, x) for the first image in the batch
        output = output.reshape(bs, len(anchor_sizes), 85, ny, nx)[0]

        class_probs = output[:, 5:]
        class_ids = np.argmax(class_probs, axis=1)
        class_conf = np.take_along_axis(class_probs, class_ids[:, np.newaxis], axis=1)
        conf = class_conf[:, 0] * output[:, 4]

        # only decode the cells that pass the confidence threshold, visiting
        # them in (anchor, y, x) order
        a_idx, y, x = np.nonzero(~(conf < 0.4))

        if len(a_idx) == 0:
            continue

        dx = output[a_idx, 0, y, x]
        dy = output[a_idx, 1, y, x]
        dw = output[a_idx, 2, y, x]
        dh = output[a_idx, 3, y, x]

        bx = ((dx * 2.0 - 0.5) + x.astype(np.float32)) * stride
        by = ((dy * 2.0 - 0.5) + y.astype(np.float32)) * stride
        bw = ((dw * 2.0) ** 2) * anchor_sizes[a_idx, 0]
        bh = ((dh * 2.0) ** 2) * anchor_sizes[a_idx, 1]

        x1 = bx - bw / 2
        y1 = by - bh / 2
        x2 = bx + bw / 2
        y2 = by + bh / 2

        # clip to the input, np.where keeps the same result as max() / min()
        # for non finite values
        x1 = np.where(x1 > 0, x1, 0)
        y1 = np.where(y1 > 0, y1, 0)
        x2 = np.where(x2 < width, x2, width)
        y2 = np.where(y2 < height, y2, height)

        box_parts.append(np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32))
        score_parts.append(conf[a_idx, y, x])
        class_id_parts.append(class_ids[a_idx, y, x])

    results = np.zeros((20, 6), np.float32)

    if not box_parts:
        return results

    all_boxes = np.concatenate(box_parts)
    all_scores = np.concatenate(score_parts)
    all_class_ids = np.concatenate(class_id_parts)

    indices = cv2.dnn.NMSBoxes(
        bboxes=xyxy_to_xywh_for_nms(all_boxes),
        scores=all_scores,
        score_threshold=0.4,
        nms_threshold=0.4,
    )

    if len(indices) > 0:
        keep = np.asarray(indices).flatten()[:20]
        count = len(keep)
        boxes = all_boxes[keep]
        results[:count, 0] = all_class_ids[keep]
        results[:count, 1] = all_scores[keep]
        results[:count, 2] = boxes[:, 1] / height
        results[:count, 3] = boxes[:, 0] / width
        results[:count, 4] = boxes[:, 3] / height
        results[:count, 5] = boxes[:, 2] / width

    return results


def __post_process_nms_yolo(predictions: np.ndarray, width, height) -> np.ndarray:
    predictions = np.squeeze(predictions)

    # transpose the output so it has order (inferences, class_ids)
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    scores = np.max(predictions[:, 4:], axis=1)
    predictions = predictions[scores > 0.4, :]
    scores = scores[scores > 0.4]
    class_ids = np.argmax(predictions[:, 4:], axis=1)

    # Rescale box
    boxes = predictions[:, :4]
    boxes_xyxy = np.ones_like(boxes)
    boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    boxes = boxes_xyxy

    # run NMS
    indices = cv2.dnn.NMSBoxes(
        xyxy_to_xywh_for_nms(boxes), scores, score_threshold=0.4, nms_threshold=0.4
    )
    detections = np.zeros((20, 6), np.float32)
    for i, (bbox, confidence, class_id) in enumerate(
        zip(boxes[indices], scores[indices], class_ids[indices])
    ):
        if i == 20:
            break

        detections[i] = [
            class_id,
            confidence,
            bbox[1] / height,
            bbox[0] / width,
            bbox[3] / height,
            bbox[2] / width,
        ]

    return detections


def post_process_yolo(output: list[np.ndarray], width: int, height: int) -> np.ndarray:
    if len(output) > 1:
        return __post_process_multipart_yolo(output, width, height)
    else:
        return __post_process_nms_yolo(output[0], width, height)


def post_process_yolox(
    predictions: np.ndarray,
    width: int,
    height: int,
    grids: np.ndarray,
    expanded_strides: np.ndarray,
) -> np.ndarray:
    predictions[..., :2] = (predictions[..., :2] + grids) * expanded_strides
    predictions[..., 2:4] = np.exp(predictions[..., 2:4]) * expanded_strides

    # process organized predictions
    predictions = predictions[0]
    boxes = predictions[:, :4]
    scores = predictions[:, 4:5] * predictions[:, 5:]

    boxes_xyxy = np.ones_like(boxes)
    boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

    cls_inds = scores.argmax(1)
    scores = scores[np.arange(len(cls_inds)), cls_inds]

    indices = cv2.dnn.NMSBoxes(
        xyxy_to_xywh_for_nms(boxes_xyxy),
        scores,
        score_threshold=0.4,
        nms_threshold=0.4,
    )

    detections = np.zeros((20, 6), np.float32)
    for i, (bbox, confidence, class_id) in enumerate(
        zip(boxes_xyxy[indices], scores[indices], cls_inds[indices])
    ):
        if i == 20:
            break

        detections[i] = [
            class_id,
            confidence,
            bbox[1] / height,
            bbox[0] / width,
            bbox[3] / height,
            bbox[2] / width,
        ]

    return detections
