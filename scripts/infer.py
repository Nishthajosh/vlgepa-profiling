"""Run the VL-JEPA pipeline on a REAL video file.

    python scripts/infer.py --mode classify --video examples/sample.webm \
        --candidates "playing guitar" "cooking" "a train arriving"
    python scripts/infer.py --mode embed  --video examples/sample.webm --query "What is the person doing?"
    python scripts/infer.py --mode decode --video examples/sample.webm --query "Describe the video." --max-new-tokens 16
    add --timing for per-component times (one run, after one warm-up run)

*** The projection layers are UNTRAINED (no public VL-JEPA weights). Classification scores and decoded
*** text are therefore NOT meaningful. This tool shows the pipeline runs end-to-end on real footage
*** and what each stage costs; it is not an accuracy demo.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu (cluster: 2.14.1+cu126)  # noqa: E402

from data.video import load_video  # noqa: E402
from models.common import parse_dtype, resolve_device, seed_everything  # noqa: E402
from models.pipeline import VLJEPAPipeline  # noqa: E402
from profiling.timer import Timer  # noqa: E402

WARNING = ("WARNING: projection layers are UNTRAINED -> scores/text below are NOT meaningful "
           "(pipeline + cost demo only).")
DEFAULT_QUERY = "What is happening in this video?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["classify", "embed", "decode"], default="classify")
    ap.add_argument("--video", default="examples/sample.webm")
    ap.add_argument("--candidates", nargs="+", default=["playing guitar", "cooking", "a train arriving"])
    ap.add_argument("--query", default=DEFAULT_QUERY)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--timing", action="store_true", help="per-component timing (1 warm-up + 1 timed run)")
    a = ap.parse_args()

    seed_everything(0)
    device, dtype = resolve_device(a.device), parse_dtype(a.dtype)
    video, info = load_video(a.video, a.frames)
    print(f"video: {info.path} | {info.num_frames} frames @ {info.fps:.2f} fps ({info.duration_s:.1f} s), "
          f"{info.width}x{info.height} | sampled frames {info.sampled_indices} -> tensor {tuple(video.shape)}")
    print(f"device: {device} | dtype: {a.dtype}")
    print(WARNING)

    pipe = VLJEPAPipeline(dtype=dtype, device=device)
    if a.mode == "classify":
        run = lambda: pipe.classify(video, [a.query], a.candidates)
    elif a.mode == "embed":
        run = lambda: pipe(video, [a.query])
    else:
        run = lambda: pipe(video, [a.query], decode=True, max_new_tokens=a.max_new_tokens)

    if a.timing:
        timer = Timer(device)
        pipe.timer = timer
        stats = timer.measure(run, warmup=1, repeats=1)
        pipe.timer = None
        print("timing (single run; " + ("CPU = correctness only" if device.type == "cpu" else "not a study result")
              + "): " + ", ".join(f"{k}={v.median_ms:.1f} ms" for k, v in stats.items() if not k.endswith("_when_run")))
    out = run()

    if a.mode == "classify":
        scores = out["scores"][0, 0].tolist()
        print(f"query: {a.query!r}")
        for rank, (s, c) in enumerate(sorted(zip(scores, a.candidates), reverse=True), 1):
            print(f"  {rank}. {c:<30} cosine={s:+.4f}")
    elif a.mode == "embed":
        e = out["embedding"][0, 0].float()
        print(f"embedding: shape {tuple(out['embedding'].shape)}, L2 norm {e.norm():.3f}, first 5 {e[:5].tolist()}")
    else:
        text = pipe.decoder.to_text(out["decoded_ids"])[0]
        print(f"decoded ({a.max_new_tokens} tokens): {text!r}")


if __name__ == "__main__":
    main()
