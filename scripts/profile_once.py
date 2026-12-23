"""Profile one configuration per component and end-to-end, print a table.

Example (laptop, correctness only):
    python scripts/profile_once.py --device cpu --frames 8 --repeats 3 --warmup 1
    python scripts/profile_once.py --system baseline --device cpu --frames 8 --repeats 3 --warmup 1
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

from models.common import parse_dtype, resolve_device, seed_everything  # noqa: E402
from profiling.env_info import env_info  # noqa: E402
from profiling.run_config import profile_config  # noqa: E402


def build_model(system: str, dtype, device, predictor_kwargs=None, encoder_mode="eager", gen_mode="eager"):
    """gen_mode = decoder mode for VL-JEPA, generation mode for the baseline (same options, fair comparison)."""
    if system == "vljepa":
        from models.pipeline import VLJEPAPipeline
        return VLJEPAPipeline(dtype=dtype, device=device, predictor_kwargs=predictor_kwargs,
                              encoder_mode=encoder_mode, decoder_mode=gen_mode)
    from baseline.generative import GenerativeBaseline
    return GenerativeBaseline(dtype=dtype, device=device, encoder_mode=encoder_mode, gen_mode=gen_mode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["vljepa", "baseline"], default="vljepa")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--queries", type=int, default=1)
    ap.add_argument("--decode-rate", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--task", choices=["embed", "classify"], default="embed")
    ap.add_argument("--num-labels", type=int, default=16)
    ap.add_argument("--visual-tokens", default="all", help="all | pooled:K")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--json", help="optional path to save the result row as JSON")
    a = ap.parse_args()

    seed_everything(0)
    device, dtype = resolve_device(a.device), parse_dtype(a.dtype)
    cfg = {"system": a.system, "frames": a.frames, "batch": a.batch, "queries": a.queries,
           "decode_rate": a.decode_rate, "max_new_tokens": a.max_new_tokens, "task": a.task,
           "num_labels": a.num_labels, "visual_tokens_mode": a.visual_tokens, "dtype": a.dtype}
    if a.system == "baseline":  # VL-JEPA-only fields do not apply (same convention as run_experiment.py)
        cfg["decode_rate"], cfg["task"] = None, "generate"
    model = build_model(a.system, dtype, device, {"visual_tokens": a.visual_tokens})
    row = profile_config(cfg, model, device, a.warmup, a.repeats)
    row.update(env_info(device))

    if device.type == "cpu":
        print("\n*** CPU run - CORRECTNESS CHECK ONLY, not a valid measurement ***")
    print(f"\nconfig: {json.dumps(cfg)}")
    print(f"{'stage':<22}{'median ms':>12}{'mean ms':>12}{'p99 ms':>12}{'n':>5}")
    stages = sorted({k.split('__')[0] for k in row if '__median_ms' in k}, key=lambda s: (s != "end_to_end", s))
    for s in stages:
        print(f"{s:<22}{row[s + '__median_ms']:>12.1f}{row[s + '__mean_ms']:>12.1f}{row[s + '__p99_ms']:>12.1f}"
              f"{row[s + '__n']:>5}")
    print(f"\npeak memory: {row['peak_allocated_mb']:.0f} MB ({row['mem_kind']}), "
          f"increase during run: {row['peak_increase_mb']:.0f} MB")
    print(f"energy: {row['energy_j_per_call']} J/call ({row['energy_method'] or row['energy_note']})")
    print(f"throughput: {row['videos_per_s']:.3f} videos/s, {row['queries_per_s']:.3f} queries/s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(row, f, indent=2, default=str)


if __name__ == "__main__":
    main()
