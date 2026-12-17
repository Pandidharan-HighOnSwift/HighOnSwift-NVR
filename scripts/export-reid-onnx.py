"""Convert torchreid's OSNet-AIN x1.0 weights to the ONNX file the dev stack uses.

Needs torch and onnx, and two downloads:
  osnet_ain.py from github.com/KaiyangZhou/deep-person-reid (MIT),
    torchreid/models/osnet_ain.py
  the MSMT17 weights from huggingface.co/kaiyangzhou/osnet

The weights were trained on MSMT17, which is released for research use. Settle
that before shipping them.

  python scripts/export-reid-onnx.py <osnet_ain.py> <weights.pth> \
    models/osnet_ain_x1_0.onnx

A file saved in the format from before PyTorch 1.6 cannot be read safely. Inspect
it and save it again with torch.save first.
"""

import argparse
import importlib.util
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model_code", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("osnet_ain", args.model_code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.osnet_ain_x1_0(num_classes=1000, pretrained=False)

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    # the classifier is only for training, and its size depends on the dataset
    state = {k: v for k, v in state.items() if not k.startswith("classifier")}
    missing, unexpected = net.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.startswith("classifier")]
    if missing or unexpected:
        raise SystemExit(f"the weights do not fit: {missing[:5]} {unexpected[:5]}")

    net.eval()
    torch.onnx.export(
        net,
        torch.zeros(1, 3, 256, 128),
        str(args.output),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
