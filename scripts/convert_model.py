#!/usr/bin/env python3
"""
Convert YOLOv5n ONNX model to RKNN format for RK3588 NPU.

Prerequisites:
    pip install rknn-toolkit2

Usage:
    python3 convert_model.py --input yolov5n.onnx --output yolov5n_person.rknn
"""

import argparse
import os
import sys

def parse_args():
    parser = argparse.ArgumentParser(description="ONNX to RKNN converter")
    parser.add_argument("--input", "-i", required=True, help="Input ONNX model path")
    parser.add_argument("--output", "-o", default="yolov5n_person.rknn", help="Output RKNN model path")
    parser.add_argument("--target", default="rk3588", help="Target platform")
    parser.add_argument("--quant", action="store_true", help="Enable INT8 quantization")
    parser.add_argument("--dataset", default=None, help="Calibration dataset for INT8 quantization")
    return parser.parse_args()

def main():
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input model not found: {args.input}")
        sys.exit(1)

    try:
        from rknn.api import RKNN
    except ImportError:
        print("Error: rknn-toolkit2 not installed.")
        print("Install with: pip install rknn-toolkit2")
        sys.exit(1)

    rknn = RKNN(verbose=True)

    # Step 1: Load ONNX model
    print(f"\n[1/5] Loading ONNX: {args.input}")
    ret = rknn.load_onnx(model=args.input)
    if ret != 0:
        print(f"Failed to load ONNX model, ret={ret}")
        sys.exit(1)

    # Step 2: Build config
    print(f"\n[2/5] Building RKNN model...")
    build_cfg = {
        "target_platform": args.target,
        "optimization_level": 3,
        "output_optimize": 1,
    }

    if args.quant:
        build_cfg["quantized_dtype"] = "asymmetric_quantized-u8"
        build_cfg["quantized_algorithm"] = "normal"
        if args.dataset:
            build_cfg["dataset"] = args.dataset

    ret = rknn.build(do_quantization=args.quant, **build_cfg)
    if ret != 0:
        print(f"Failed to build RKNN model, ret={ret}")
        sys.exit(1)

    # Step 3: Export
    print(f"\n[3/5] Exporting RKNN model: {args.output}")
    ret = rknn.export_rknn(args.output)
    if ret != 0:
        print(f"Failed to export RKNN model, ret={ret}")
        sys.exit(1)

    # Step 4: Accuracy analysis (optional)
    print(f"\n[4/5] Accuracy analysis...")
    try:
        ret = rknn.accuracy_analysis(inputs=["./calibration/0001.jpg"])
        if ret != 0:
            print(f"Accuracy analysis skipped (no calibration data)")
    except Exception:
        print(f"Accuracy analysis skipped")

    # Step 5: Release
    print(f"\n[5/5] Done. Model saved to: {args.output}")
    rknn.release()
    print(f"\nModel size: {os.path.getsize(args.output) / 1024:.1f} KB")

if __name__ == "__main__":
    main()
