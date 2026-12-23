"""Cross-check C++ state keys and trace every logical PyTorch operator."""

from pathlib import Path
import argparse, csv, hashlib, json, subprocess, sys, tempfile

import torch
from torch import nn
from torch.fx import symbolic_trace, Node
from torch.fx.passes.shape_prop import ShapeProp


def shape(dims, batched=True):
    return (
        "x".join(
            (["N"] if batched else []) + [str(d) for d in list(dims)[int(batched) :]]
        )
        or "scalar"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.repo.resolve()
    sys.path.insert(0, str(root / "example/cifar10/scripts"))
    import state_dict
    from torch_reference import load_model

    torch.set_num_threads(1)
    torch.manual_seed(42)
    items = []
    fields = []
    meta = dict(
        binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        torch=torch.__version__,
        models={},
    )
    local = root / "example/cifar10/weights/local"
    local.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local) as folder, torch.no_grad():
        for name in ("resnet18", "mobilenetv2"):
            path = Path(folder) / (name + ".bin")
            subprocess.run(
                [
                    str(args.binary.resolve()),
                    "--mode=init",
                    "--device=cpu",
                    f"--model={name}",
                    "--seed=42",
                    f"--output={path}",
                ],
                check=True,
            )
            state = state_dict.read(path)
            ref = load_model(name, path).eval()
            if state.keys() != ref.state_dict().keys():
                raise ValueError(f"Different state keys for {name}")
            params = dict(ref.named_parameters())
            for k, t in ref.state_dict().items():
                a = state[k]
                if (
                    t.numpy().dtype != a.dtype
                    or tuple(t.shape) != a.shape
                    or t.numpy().tobytes() != a.tobytes()
                ):
                    raise ValueError((k, a.shape, t.shape))
                fields.append(
                    dict(
                        model=name,
                        name=k,
                        role="parameter" if k in params else "buffer",
                        shape=shape(a.shape, False),
                        elements=a.size,
                        dtype=str(a.dtype),
                    )
                )
            meta["models"][name] = dict(
                state_tensors=len(state),
                parameter_tensors=len(params),
                parameters=sum(p.numel() for p in params.values()),
                weight_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            network = symbolic_trace(ref)
            for side in (32, 64):
                ShapeProp(network).propagate(torch.zeros((1, 3, side, side)))
                npar = 0
                for i, node in enumerate(network.graph.nodes):
                    if "tensor_meta" not in node.meta:
                        raise ValueError(node)
                    y = node.meta["tensor_meta"]
                    xs = [n for n in node.all_input_nodes if isinstance(n, Node)]
                    spec = ""
                    kind = str(node.target).split(".")[-1]
                    nparam = 0
                    identifier = node.name
                    if node.op == "call_module":
                        identifier = node.target
                        op = network.get_submodule(node.target)
                        kind = type(op).__name__
                        nparam = sum(x.numel() for x in op.parameters())
                        if isinstance(op, nn.Conv2d):
                            spec = f"k={op.kernel_size[0]} stride={op.stride[0]} pad={op.padding[0]} groups={op.groups} bias={op.bias is not None}"
                        elif isinstance(op, nn.BatchNorm2d):
                            spec = f"eps={op.eps} momentum={op.momentum} affine={op.affine}"
                        elif isinstance(op, nn.Linear):
                            spec = f"in={op.in_features} out={op.out_features} bias={op.bias is not None}"
                    elif node.op == "call_function":
                        kind = node.target.__name__
                    elif node.op in {"placeholder", "output"}:
                        kind = node.op
                    npar += nparam
                    items.append(
                        dict(
                            model=name,
                            side=side,
                            index=i,
                            layer=identifier,
                            op=kind,
                            inputs=" | ".join(
                                f"{x.name} {shape(x.meta['tensor_meta'].shape)}"
                                for x in xs
                            ),
                            output=shape(y.shape),
                            parameters=nparam,
                            configuration=spec,
                            output_name=node.name,
                        )
                    )
                if (
                    npar != meta["models"][name]["parameters"]
                    or items[-1]["output"] != "Nx10"
                ):
                    raise ValueError((name, side, npar))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("layers.csv", items), ("state-fields.csv", fields)):
        with (args.output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "layers.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
