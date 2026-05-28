"""
DEIM: DETRs with YOLO-like Performance
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.

ONNX inference for model without post-processing
Handles post-processing manually: sigmoid -> topk -> cxcywh2xyxy -> scale back
"""

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageDraw


def resize_with_aspect_ratio(image, size, interpolation=Image.BILINEAR):
    """Resizes an image while maintaining aspect ratio and pads it."""
    original_width, original_height = image.size
    ratio = min(size / original_width, size / original_height)
    new_width = int(original_width * ratio)
    new_height = int(original_height * ratio)
    image = image.resize((new_width, new_height), interpolation)

    # Create a new image with the desired size and paste the resized image onto it
    new_image = Image.new("RGB", (size, size))
    new_image.paste(image, ((size - new_width) // 2, (size - new_height) // 2))
    return new_image, ratio, (size - new_width) // 2, (size - new_height) // 2


def mod(a, b):
    """Modulo operation for label calculation"""
    out = a - a // b * b
    return out


def postprocess(pred_logits, pred_boxes, orig_size, num_classes=2, num_top_queries=300, use_focal_loss=True):
    """
    Manual post-processing for DEIM outputs

    Args:
        pred_logits: (N, num_queries, num_classes)
        pred_boxes: (N, num_queries, 4) - normalized cxcywh
        orig_size: (height, width) of original input image (after letterbox)
        num_classes: number of object classes
        num_top_queries: number of top queries to keep
        use_focal_loss: whether focal loss was used (sigmoid instead of softmax)

    Returns:
        labels: (N, num_top_queries)
        boxes: (N, num_top_queries, 4) - xyxy format, scaled to orig_size
        scores: (N, num_top_queries)
    """
    orig_size_tensor = torch.tensor([[orig_size[0], orig_size[1]]])

    # Convert boxes from cxcywh to xyxy
    bbox_pred = torch.zeros_like(pred_boxes)
    bbox_pred[..., 0] = pred_boxes[..., 0] - pred_boxes[..., 2] / 2  # x1
    bbox_pred[..., 1] = pred_boxes[..., 1] - pred_boxes[..., 3] / 2  # y1
    bbox_pred[..., 2] = pred_boxes[..., 0] + pred_boxes[..., 2] / 2  # x2
    bbox_pred[..., 3] = pred_boxes[..., 1] + pred_boxes[..., 3] / 2  # y2

    # Scale boxes to original image size
    bbox_pred *= orig_size_tensor.repeat(1, 2).unsqueeze(1)

    if use_focal_loss:
        # Sigmoid and topk - DEIM uses focal loss
        scores = torch.sigmoid(pred_logits)
        scores, index = torch.topk(scores.flatten(1), num_top_queries, dim=-1)
        labels = mod(index, num_classes)
        index = index // num_classes
        boxes = bbox_pred.gather(
            dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1])
        )
    else:
        # Softmax
        scores = F.softmax(pred_logits, dim=-1)
        scores, labels = scores.max(dim=-1)
        if scores.shape[1] > num_top_queries:
            scores, index = torch.topk(scores, num_top_queries, dim=-1)
            labels = torch.gather(labels, dim=1, index=index)
            boxes = torch.gather(
                bbox_pred, dim=1, index=index.unsqueeze(-1).tile(1, 1, bbox_pred.shape[-1])
            )

    return labels, boxes, scores


def draw(images, labels, boxes, scores, ratios, paddings, thrh=0.4, class_names=None):
    if class_names is None:
        class_names = {0: "person", 1: "car"}  # 默认类别名称
    result_images = []
    for i, im in enumerate(images):
        draw = ImageDraw.Draw(im)
        scr = scores[i]
        lab = labels[i][scr > thrh]
        box = boxes[i][scr > thrh]
        scr = scores[i][scr > thrh]

        ratio = ratios[i]
        pad_w, pad_h = paddings[i]

        for lbl, bb, sc in zip(lab, box, scr):
            # Adjust bounding boxes according to the resizing and padding
            bb = [
                (bb[0] - pad_w) / ratio,
                (bb[1] - pad_h) / ratio,
                (bb[2] - pad_w) / ratio,
                (bb[3] - pad_h) / ratio,
            ]
            # 不同类别用不同颜色
            color = "red" if int(lbl) == 0 else "green"
            draw.rectangle(bb, outline=color, width=2)
            class_name = class_names.get(int(lbl), f"cls{int(lbl)}")
            draw.text((bb[0], bb[1]-15), text=f"{class_name} {sc:.2f}", fill=color)

        result_images.append(im)
    return result_images


def process_image(sess, im_pil, input_size=640, num_classes=2, threshold=0.4, class_names=None):
    # Resize image while preserving aspect ratio
    resized_im_pil, ratio, pad_w, pad_h = resize_with_aspect_ratio(im_pil, input_size)

    # 1. 转成 Tensor    (H, W, C) -> (C, H, W)
    # 2. 转 float       uint8 -> float32
    # 3. 归一化到 [0,1]  pixel / 255
    transforms = T.Compose(
        [
            T.ToTensor(),
        ]
    )
    im_data = transforms(resized_im_pil).unsqueeze(0)

    output = sess.run(
        output_names=None,
        input_feed={"images": im_data.numpy()},
    )

    pred_logits, pred_boxes = output
    pred_logits = torch.from_numpy(pred_logits)
    pred_boxes = torch.from_numpy(pred_boxes)

    # Print output shapes for debugging
    print(f"pred_logits shape: {pred_logits.shape}")
    print(f"pred_boxes shape: {pred_boxes.shape}")

    # Post-processing
    orig_size = (resized_im_pil.size[1], resized_im_pil.size[0])  # (h, w)
    labels, boxes, scores = postprocess(pred_logits, pred_boxes, orig_size, num_classes=num_classes)

    result_images = draw([im_pil], labels, boxes, scores, [ratio], [(pad_w, pad_h)], thrh=threshold, class_names=class_names)
    result_images[0].save("onnx_result_no_postprocess.jpg")
    print("Image processing complete. Result saved as 'onnx_result_no_postprocess.jpg'.")


def process_video(sess, video_path, input_size=640, num_classes=2, threshold=0.4, class_names=None):
    cap = cv2.VideoCapture(video_path)

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("onnx_result_no_postprocess.mp4", fourcc, fps, (orig_w, orig_h))

    frame_count = 0
    print("Processing video frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to PIL image
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Resize frame while preserving aspect ratio
        resized_frame_pil, ratio, pad_w, pad_h = resize_with_aspect_ratio(frame_pil, input_size)

        transforms = T.Compose(
            [
                T.ToTensor(),
            ]
        )
        im_data = transforms(resized_frame_pil).unsqueeze(0)

        output = sess.run(
            output_names=None,
            input_feed={"images": im_data.numpy()},
        )

        pred_logits, pred_boxes = output
        pred_logits = torch.from_numpy(pred_logits)
        pred_boxes = torch.from_numpy(pred_boxes)

        # Post-processing
        orig_size = (resized_frame_pil.size[1], resized_frame_pil.size[0])
        labels, boxes, scores = postprocess(pred_logits, pred_boxes, orig_size, num_classes=num_classes)

        # Draw detections on the original frame
        result_images = draw([frame_pil], labels, boxes, scores, [ratio], [(pad_w, pad_h)], thrh=threshold, class_names=class_names)
        frame_with_detections = result_images[0]

        # Convert back to OpenCV image
        frame = cv2.cvtColor(np.array(frame_with_detections), cv2.COLOR_RGB2BGR)

        # Write the frame
        out.write(frame)
        frame_count += 1

        if frame_count % 10 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print("Video processing complete. Result saved as 'onnx_result_no_postprocess.mp4'.")


def main(args):
    """Main function."""
    # Load the ONNX model
    sess = ort.InferenceSession(args.onnx)
    print(f"Using device: {ort.get_device()}")

    # Get input size from model input shape
    input_shape = sess.get_inputs()[0].shape
    input_size = input_shape[2]  # assuming square input (1, 3, H, W)
    print(f"Model input size: {input_shape}")

    # Default class names: 0=person, 1=car
    class_names = {0: "person", 1: "car"}

    input_path = args.input

    try:
        # Try to open the input as an image
        im_pil = Image.open(input_path).convert("RGB")
        process_image(sess, im_pil, input_size=input_size, num_classes=args.num_classes,
                      threshold=args.threshold, class_names=class_names)
    except IOError:
        # Not an image, process as video
        process_video(sess, input_path, input_size=input_size, num_classes=args.num_classes,
                      threshold=args.threshold, class_names=class_names)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True, help="Path to the ONNX model file.")
    parser.add_argument(
        "--input", type=str, required=True, help="Path to the input image or video file."
    )
    parser.add_argument(
        "--num_classes", type=int, default=2, help="Number of object classes."
    )
    parser.add_argument(
        "--threshold", type=float, default=0.4, help="Confidence threshold for detections."
    )
    args = parser.parse_args()
    main(args)


# python tools/inference/deim_onnx_inf_no_postprocess.py --onnx best_stg2_deim_no_postprocess_640x640.onnx --input test.jpg
