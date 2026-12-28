"""Show one image going through a trained bottleneck checkpoint.

Prints the 11 predicted attributes (value and probability), the resulting 31-value
bottleneck vector, and the class the Linear(31, 5) head picks from it. Optionally saves
a figure.

  python scripts/demo_example.py --checkpoint <.../bottleneck_seed0/last.pt> \
      --image <a PBC image> --out demo.png

Use a SOURCE (PBC) image. This script refuses paths that look like Raabin/LISC: a target
image shown in a figure is a retained target-domain look that CLAUDE.md sec 3 does not
permit for a new figure, and a demo is not worth spending that on. It reads one file,
writes nothing but the optional figure, and touches no ledger.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.transforms import build_eval_transform  # noqa: E402
from src.eval import load_checkpoint  # noqa: E402

TARGET_MARKERS = ("raabin", "lisc")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--mode", choices=["soft", "hard"], default="soft")
    ap.add_argument("--out", type=Path, default=None, help="optional PNG figure")
    args = ap.parse_args(argv)

    if any(m in str(args.image).lower() for m in TARGET_MARKERS):
        ap.error("refusing a Raabin/LISC image: use a PBC image (see the docstring)")

    cfg, _, label_space, model, _ = load_checkpoint(args.checkpoint)
    if cfg.model.type == "baseline":
        ap.error("the baseline has no attribute layer; pass a bottleneck or control checkpoint")
    if cfg.model.type == "control":
        print("note: a control's attribute heads are unsupervised (lambda 0); "
              "their values are not attribute predictions.")

    image = Image.open(args.image).convert("RGB")
    x = build_eval_transform(cfg)(image).unsqueeze(0)
    with torch.no_grad():
        out = model(x, mode=args.mode)
        attrs = [torch.softmax(l, dim=1)[0] for l in out.attribute_logits]
        class_p = torch.softmax(out.class_logits, dim=1)[0]

    print(f"\nimage      : {args.image}")
    print(f"checkpoint : {args.checkpoint}  ({cfg.model.type}, mode {args.mode})\n")
    print("Predicted attributes")
    rows = []
    for (column, values), p in zip(label_space.attributes.items(), attrs):
        k = int(p.argmax())
        rows.append((column, values[k], float(p[k])))
        print(f"  {column:28s} {values[k]:20s} {float(p[k]):.2f}")
    print("\nClass probabilities (from the 31-value bottleneck vector)")
    for name, p in sorted(zip(label_space.classes, class_p.tolist()), key=lambda t: -t[1]):
        print(f"  {name:12s} {p:.3f}")
    print(f"\n-> predicted class: {label_space.classes[int(class_p.argmax())]}")

    if args.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(15, 5),
                                         gridspec_kw={"width_ratios": [1, 1.6, 1]})
        a0.imshow(image); a0.axis("off"); a0.set_title("input")
        a1.barh([r[0] for r in rows][::-1], [r[2] for r in rows][::-1])
        for i, r in enumerate(rows[::-1]):
            a1.text(r[2] + 0.01, i, r[1], va="center", fontsize=9)
        a1.set_xlim(0, 1.5); a1.set_title("predicted attributes (prob.)")
        a2.barh(label_space.classes[::-1], class_p.tolist()[::-1], color="#B0305A")
        a2.set_xlim(0, 1); a2.set_title("class from attributes only")
        fig.tight_layout(); fig.savefig(args.out, dpi=150)
        print(f"figure written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
