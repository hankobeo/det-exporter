"""
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.

Export ONNX WITH post-processing (includes sigmoid, topk, bbox scaling)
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
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            # Force shapes to be static (batch=1)
            orig_target_sizes = orig_target_sizes.reshape(1, 2)
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    model = Model()

    height = args.height
    width = args.width
    data = torch.rand(1, 3, height, width)
    size = torch.tensor([[height, width]], dtype=torch.float32)
    _ = model(data, size)

    # Static input shape, no dynamic axes
    dynamic_axes = None

    output_file = args.resume.replace(".pth", f"_with_postprocess_{height}x{width}.onnx") if args.resume else f"model_with_postprocess_{height}x{width}.onnx"

    torch.onnx.export(
        model,
        (data, size),
        output_file,
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"],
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

        dynamic = False
        input_shapes = {"images": data.shape, "orig_target_sizes": size.shape}
        onnx_model_simplify, check = onnxsim.simplify(output_file, test_input_shapes=input_shapes)
        onnx.save(onnx_model_simplify, output_file)
        print(f"Simplify onnx model {check}...")

    # Force static shapes in ONNX model (for better visualization in Netron)
    # import onnx
    # onnx_model = onnx.load(output_file)

    # # Helper function to set tensor shape
    # def set_tensor_shape(tensor, shape):
    #     tensor.type.tensor_type.shape.Clear()
    #     for dim in shape:
    #         dim_proto = tensor.type.tensor_type.shape.dim.add()
    #         if isinstance(dim, int):
    #             dim_proto.dim_value = dim
    #         else:
    #             dim_proto.dim_param = str(dim)

    # # Set input shapes
    # num_top_queries = cfg.postprocessor.num_top_queries
    # set_tensor_shape(onnx_model.graph.input[0], (1, 3, height, width))  # images
    # set_tensor_shape(onnx_model.graph.input[1], (1, 2))                # orig_target_sizes

    # # Set output shapes
    # set_tensor_shape(onnx_model.graph.output[0], (1, num_top_queries))     # labels
    # set_tensor_shape(onnx_model.graph.output[1], (1, num_top_queries, 4)) # boxes
    # set_tensor_shape(onnx_model.graph.output[2], (1, num_top_queries))     # scores

    # onnx.save(onnx_model, output_file)
    # print("Set static shapes in ONNX model done...")

    print(f"Exported ONNX model (with post-processing): {output_file}")
    print(f"Input shapes:")
    print(f"  - images: (1, 3, {height}, {width}) - static resolution")
    print(f"  - orig_target_sizes: (1, 2) - [height, width] of input image")
    print(f"Output shapes:")
    print(f"  - labels: (1, num_top_queries)")
    print(f"  - boxes: (1, num_top_queries, 4) - xyxy format in pixel coordinates")
    print(f"  - scores: (1, num_top_queries)")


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



# 默认 640x640
# python tools/deployment/export_onnx_with_postprocess.py -c configs/dfine/custom/dfine_hgnetv2_s_custom.yml -r best_stg2_dfine.pth

# 指定分辨率 416x416
# python tools/deployment/export_onnx_with_postprocess.py -c configs/dfine/custom/dfine_hgnetv2_s_custom.yml -r best_stg2_dfine.pth --height 416 --width 416

# 或使用短参数
# python tools/deployment/export_onnx_with_postprocess.py -c configs/dfine/custom/dfine_hgnetv2_s_custom.yml -r best_stg2_dfine.pth -H 416 -W 416
