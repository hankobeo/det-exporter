"""
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.

Export ONNX without post-processing (no bbox scaling, user handles post-processing)
"""

import os
import sys

# 添加项目根目录
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# 添加dfine模型目录，以便找到src.core
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../models/dfine"))

import torch
import torch.nn as nn

from src.core import YAMLConfig


def main(
    args,
):
    """main"""
    cfg = YAMLConfig(args.config, resume=args.resume)

    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if "ema" in checkpoint:
            state = checkpoint["ema"]["module"]
        else:
            state = checkpoint["model"]

        # NOTE load train mode state -> convert to deploy mode
        cfg.model.load_state_dict(state)

    else:
        # raise AttributeError('Only support resume to load model.state_dict by now.')
        print("not load model.state_dict, use default init state dict...")

    class Model(nn.Module):
        def __init__(
            self,
        ) -> None:
            super().__init__()
            self.model = cfg.model.deploy()

        def forward(self, images):
            outputs = self.model(images)
            # Return raw outputs: pred_logits and pred_boxes
            return outputs["pred_logits"], outputs["pred_boxes"]

    model = Model()

    height = args.height
    width = args.width
    data = torch.rand(1, 3, height, width)
    _ = model(data)

    # Static input shape, no dynamic axes
    dynamic_axes = None

    output_file = args.resume.replace(".pth", f"_no_postprocess_{height}x{width}.onnx") if args.resume else f"model_no_postprocess_{height}x{width}.onnx"

    torch.onnx.export(
        model,
        data,
        output_file,
        input_names=["images"],
        output_names=["pred_logits", "pred_boxes"],
        dynamic_axes=dynamic_axes,
        opset_version=16,
        verbose=False,
        do_constant_folding=True,
    )

    if args.check:
        import onnx

        onnx_model = onnx.load(output_file)
        onnx.checker.check_model(onnx_model)
        print("Check export onnx model done...")

    if args.simplify:
        import onnx
        import onnxsim

        dynamic = True
        input_shapes = {"images": data.shape} if dynamic else None
        onnx_model_simplify, check = onnxsim.simplify(output_file, test_input_shapes=input_shapes)
        onnx.save(onnx_model_simplify, output_file)
        print(f"Simplify onnx model {check}...")

    print(f"Exported ONNX model (without post-processing): {output_file}")
    print(f"Input shape: images (1, 3, {height}, {width}) - static resolution")
    print("Outputs: pred_logits, pred_boxes (normalized cxcywh format)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        "-c",
        default="configs/dfine/dfine_hgnetv2_l_coco.yml",
        type=str,
    )
    parser.add_argument(
        "--resume",
        "-r",
        type=str,
    )
    parser.add_argument(
        "--height",
        "-H",
        type=int,
        default=640,
        help="Input image height",
    )
    parser.add_argument(
        "--width",
        "-W",
        type=int,
        default=640,
        help="Input image width",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        default=True,
    )
    args = parser.parse_args()
    main(args)


# # 默认 640x640
# python tools/deployment/export_onnx_no_postprocess.py -c configs/dfine/custom/dfine_hgnetv2_s_custom.yml -r best_stg2_dfine.pth

# # 指定分辨率 416x416
# python tools/deployment/export_onnx_no_postprocess.py -c configs/dfine/custom/dfine_hgnetv2_s_custom.yml -r best_stg2_dfine.pth --height 416 --width 416

# # 或使用短参数
# python tools/deployment/export_onnx_no_postprocess.py -c configs/dfine/custom/dfine_hgnetv2_s_custom.yml -r best_stg2_dfine.pth -H 416 -W 416