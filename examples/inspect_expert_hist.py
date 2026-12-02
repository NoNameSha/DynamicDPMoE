#!/usr/bin/env python
"""Inspect an expert-activation histogram .npy written by MOE_EXPERT_HIST_MODE.

The DP-noising step (`dp_histogram`) is OPT-IN: it only runs when you pass
``--dp_epsilon``. Without that flag the script just prints the histogram.

──────────────────────────────────────────────────────────────────────────────
Usage — inspect only (no DP noise)
──────────────────────────────────────────────────────────────────────────────
    # use the default path baked into the script
    python examples/inspect_expert_hist.py

    # specify a path
    python examples/inspect_expert_hist.py \\
        logs/SST2/expert_hist_record_k1_r1_partitioned_N1000.npy

    # show more experts per layer
    python examples/inspect_expert_hist.py <path.npy> --top_k 16

    # show every expert (no truncation)
    python examples/inspect_expert_hist.py logs/SST2/expert_hist_record_k1_r1_partitioned.npy --all #logs/SST2/expert_hist_record_k1_r1_partitioned_N1000.npy --all

──────────────────────────────────────────────────────────────────────────────
Usage — DP-noised release (one-shot Laplace or Gaussian on h_bar)
──────────────────────────────────────────────────────────────────────────────
The input must be a record-level histogram, i.e. the average normalized
routing frequency

    h_bar = (1/N) sum_i h_i,   h_{i,l,e} = (1/T_i) sum_t 1[e in TopM]/m_l,

so every layer row sums to 1 (||h_{i,l}||_1 = 1, ||h_{i,l}||_2 <= 1/sqrt(m_l)).
Pick the mechanism with --dp_mechanism:

  laplace (default)   h_tilde = h_bar + Lap(Delta_1 / eps),  Delta_1 = 2L / N
                      pure eps-DP (delta = 0); independent of m_l.
  gaussian            h_tilde = h_bar + N(0, sigma_sel^2 Delta_2^2 I),
                      Delta_2 = sqrt(2 * sum_l 1/m_l) / N,  (eps, delta)-DP
                      with sigma_sel from opacus (steps=1, sample_rate=1.0).

``L`` / ``N`` / ``m_l`` are read from <input>.meta.json (records_per_layer,
num_samples, m_per_layer). Laplace grows as L, Gaussian as sqrt(L/m), so
Gaussian is usually the quieter of the two at moderate eps — at the cost of
delta > 0.

    # minimal: just pass --dp_epsilon (Laplace)
    python examples/inspect_expert_hist.py <path.npy> --dp_epsilon 1.0

    # Gaussian instead
    python examples/inspect_expert_hist.py <path.npy> \\
        --dp_epsilon 1.0 --dp_mechanism gaussian --dp_delta 1e-5

    # full control
    python examples/inspect_expert_hist.py logs/SST2/expert_hist_record.npy \\
        --dp_epsilon 1.0 --dp_mechanism laplace --dp_seed 42 \\
        --dp_out logs/SST2/noisy_eps1.npy

──────────────────────────────────────────────────────────────────────────────
Flags
──────────────────────────────────────────────────────────────────────────────
    positional npy_path     input hist .npy
    --top_k N               per-layer top-N experts to print (default 8)
    --all                   print every expert (overrides --top_k)
    --dp_epsilon EPS        ★ triggers dp_histogram. Omit → no noise added.
    --dp_mechanism M        laplace (default) | gaussian
    --dp_delta D            gaussian only (default 1e-5); Laplace forces 0
    --dp_m M                gaussian only: override m_l (default: meta)
    --dp_num_records N      override N (default: meta)
    --dp_seed S             reproducible noise
    --dp_out PATH           default <input>.dp_{mechanism}_eps{eps}.npy
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np


def _collapse_numeric_arrays(text: str) -> str:
    """Rewrite pure-numeric JSON arrays onto a single line.

    Matches ``[ <numbers, possibly multi-line> ]`` where every element is
    a JSON number (int, float, scientific). String arrays and arrays of
    dicts (e.g. router_module, dp_ranking_per_layer) are left untouched.
    """
    pattern = re.compile(r"\[\s*([0-9eE+\-.,\s]+?)\s*\]")
    def _join(m):
        items = [x.strip() for x in m.group(1).split(",") if x.strip()]
        return "[" + ", ".join(items) + "]"
    return pattern.sub(_join, text)


def dp_histogram(
    hist,
    num_layers,
    num_records,
    target_epsilon,
    mechanism="laplace",
    target_delta=1e-5,
    m_per_layer=None,
    seed=None,
    records_per_layer=None,
):
    """Privatize the average routing histogram with ONE additive-noise release.

    ``hist`` is ``h_bar`` — the average over records of the length-normalized
    per-record routing histogram, so each layer row sums to 1, i.e.
    ``||h_{i,l}||_1 = 1`` and ``||h_{i,l}||_2 <= 1/sqrt(m_l)``.

    ``mechanism="laplace"`` (pure eps-DP, delta = 0). Each layer contributes at
    most 2 to the L1 distance between neighbours, so

        Delta_1 = 2L / N,   h_tilde = h_bar + Lap(Delta_1 / eps).

    The bound is independent of ``m_l``: a row's L1 mass is 1 however many
    experts the router activates.

    ``mechanism="gaussian"`` ((eps, delta)-DP). Using the L2 bound

        Delta_2 = sqrt(2 * sum_l 1/m_l) / N,
        h_tilde = h_bar + N(0, sigma_sel^2 Delta_2^2 I),

    with ``sigma_sel`` from ``opacus.get_noise_multiplier`` for a single
    release (``steps=1, sample_rate=1.0``). Needs ``m_per_layer``.

    ``records_per_layer`` (partitioned collection only): each record touches
    exactly one layer, so parallel composition gives the per-row sensitivity
    ``2 / N_l`` (L1) or ``sqrt(2/m_l) / N_l`` (L2), and the noise scale
    becomes row-dependent.

    Returns a dict with ``noisy / mechanism / sensitivity / scale /
    noise_std / sigma_sel``; ``sensitivity``, ``scale`` and ``noise_std`` are
    scalars, or per-row arrays in the partitioned case. ``scale`` is the
    Laplace ``b`` or the Gaussian std.
    """
    mech = str(mechanism).lower()
    if mech not in ("laplace", "gaussian"):
        raise ValueError(f"mechanism must be 'laplace' or 'gaussian', got {mechanism!r}")
    eps = float(target_epsilon)
    if eps <= 0:
        raise ValueError(f"dp_epsilon must be > 0, got {eps}")

    n_l = (np.maximum(1.0, np.asarray(records_per_layer, dtype=np.float64))
           if records_per_layer is not None else None)

    if mech == "laplace":
        sigma_sel = None
        if n_l is not None:
            sensitivity = 2.0 / n_l                                  # [L]
        else:
            sensitivity = 2.0 * float(num_layers) / float(max(1, int(num_records)))
        scale = sensitivity / eps                                    # Laplace b
        noise_std = scale * math.sqrt(2.0)
    else:
        if m_per_layer is None:
            raise ValueError("mechanism='gaussian' needs m_per_layer for the L2 bound")
        from opacus.accountants.utils import get_noise_multiplier

        sigma_sel = get_noise_multiplier(
            target_epsilon=eps,
            target_delta=float(target_delta),
            steps=1,
            sample_rate=1.0,   # one-shot release over the whole dataset
        )
        m = np.asarray(m_per_layer, dtype=np.float64)
        if n_l is not None:
            sensitivity = np.sqrt(2.0 / m) / n_l                     # [L]
        else:
            sensitivity = (math.sqrt(2.0 * float(np.sum(1.0 / m)))
                           / float(max(1, int(num_records))))
        scale = sigma_sel * sensitivity                              # Gaussian std
        noise_std = scale

    scale_arg = scale[:, None] if np.ndim(scale) else scale
    rng = np.random.default_rng(seed)
    if mech == "laplace":
        noise = rng.laplace(loc=0.0, scale=scale_arg, size=hist.shape)
    else:
        noise = rng.normal(loc=0.0, scale=scale_arg, size=hist.shape)

    return {
        "noisy": hist.astype(np.float64) + noise,
        "mechanism": mech,
        "sensitivity": sensitivity,
        "scale": scale,
        "noise_std": noise_std,
        "sigma_sel": sigma_sel,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("npy_path", nargs="?", default="logs/SST2/expert_hist_record_k4_r1.npy")   # expert_hist_record_k4_r1
    p.add_argument("--top_k", type=int, default=8,
                   help="Number of most-activated experts to print per layer.")
    p.add_argument("--all", action="store_true",
                   help="Print counts for every expert (overrides --top_k).")
    # DP-noised release. If --dp_epsilon is set, write a noised copy of h_bar:
    #   laplace  → L1 bound Delta_1 = 2L/N, b = Delta_1/eps, pure eps-DP
    #   gaussian → L2 bound Delta_2 = sqrt(2*sum_l 1/m_l)/N, (eps, delta)-DP
    p.add_argument("--dp_epsilon", type=float, default=None,
                   help="If set, also write a DP-noised .npy copy.")
    p.add_argument("--dp_mechanism", choices=("laplace", "gaussian"),
                   default="laplace",
                   help="Noise mechanism for the release (default: laplace).")
    p.add_argument("--dp_num_records", type=int, default=None,
                   help="Override N; default = records_per_layer / "
                        "num_samples from .meta.json.")
    p.add_argument("--dp_seed", type=int, default=None)
    p.add_argument("--dp_delta", type=float, default=1e-5,
                   help="Gaussian only; ignored by Laplace (pure eps-DP).")
    p.add_argument("--dp_m", type=int, default=None,
                   help="Gaussian only: override m_l (experts activated per "
                        "token) for every layer; default = meta m_per_layer.")
    p.add_argument("--dp_out", type=str, default=None,
                   help="Output path for the noised .npy; default = "
                        "<input>.dp_eps{eps}.npy")
    args = p.parse_args()

    if not os.path.isfile(args.npy_path):
        sys.exit(f"[err] not found: {args.npy_path}")

    hist = np.load(args.npy_path)
    if hist.ndim != 2:
        sys.exit(f"[err] expected 2-D array [layers, experts], got {hist.shape}")
    L, E = hist.shape

    meta_path = os.path.splitext(args.npy_path)[0] + ".meta.json"
    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

    layer_idx = meta.get("layer_index", list(range(L)))
    routers   = meta.get("router_module", [""] * L)
    top_k_router = meta.get("top_k")
    n_samples    = meta.get("num_samples")
    model_name   = meta.get("model_name")
    task_name    = meta.get("task_name")
    is_freq      = meta.get("normalization") == "per_record_frequency" \
                   or np.issubdtype(hist.dtype, np.floating)

    def _fmt(v):
        return f"{v:.6f}" if is_freq else f"{int(v)}"

    print(f"File:        {args.npy_path}")
    print(f"Shape:       {hist.shape}  (MoE layers x experts)")
    if model_name: print(f"Model:       {model_name}")
    if task_name:  print(f"Task:        {task_name}")
    if n_samples is not None:  print(f"Samples:     {n_samples}")
    if top_k_router is not None: print(f"Router top-k: {top_k_router}")
    if is_freq:
        print(f"Mode:        record-normalized frequency "
              f"(h_bar; each row sums to 1)")
        if meta.get("m_per_layer"):
            print(f"m_per_layer: {sorted(set(meta['m_per_layer']))}")
        if meta.get("l1_sensitivity") is not None:
            print(f"Delta_L1:    {meta['l1_sensitivity']:.6e}  (Laplace release)")
        if meta.get("l2_sensitivity") is not None:
            print(f"Delta_L2:    {meta['l2_sensitivity']:.6e}")
    print(f"Total:       {_fmt(hist.sum())}")
    print("=" * 72)

    k = E if args.all else min(args.top_k, E)
    for row in range(L):
        counts = hist[row]
        total = float(counts.sum())
        if total == 0:
            print(f"[layer {layer_idx[row]:>3}]  {routers[row]}  (no picks)")
            continue
        order = np.argsort(-counts)[:k]
        # Show E#:value (share%)
        parts = [f"E{int(e)}:{_fmt(counts[e])}({100.0*counts[e]/total:5.2f}%)"
                 for e in order if counts[e] > 0]
        active = int((counts > 0).sum())
        header = (f"[layer {layer_idx[row]:>3}]  total={_fmt(total)}  "
                  f"active_experts={active}/{E}")
        if routers[row]:
            header += f"  ({routers[row]})"
        print(header)
        print("   top-{}: {}".format(k, ", ".join(parts)))

    # ---------------------------------------------------------------- #
    #  Optional: DP-noised release                                      #
    #    laplace  : h_tilde = h_bar + Lap(Delta_1/eps), Delta_1 = 2L/N  #
    #    gaussian : h_tilde = h_bar + N(0, (sigma_sel*Delta_2)^2 I)     #
    # ---------------------------------------------------------------- #
    if args.dp_epsilon is not None:
        if not is_freq:
            sys.exit(
                "[err] --dp_epsilon expects a record-normalized histogram "
                "(collect with --moe_expert_hist_record_level True). Raw token "
                "counts have length-dependent sensitivity and are not releasable "
                "with Delta_sel."
            )

        # m_l: experts activated per token in layer l (Gaussian / L2 bound only).
        m_per_layer = None
        if args.dp_mechanism == "gaussian":
            if args.dp_m is not None:
                m_per_layer = [int(args.dp_m)] * L
            else:
                m_per_layer = meta.get("m_per_layer") or (
                    [int(top_k_router)] * L if top_k_router else None
                )
            if not m_per_layer:
                sys.exit("[err] --dp_mechanism gaussian needs m_per_layer in the "
                         "meta (or --dp_m).")
            if len(m_per_layer) != L:
                sys.exit(f"[err] m_per_layer has {len(m_per_layer)} entries, "
                         f"hist has {L} rows.")

        # N: number of records averaged into h_bar.
        recs = meta.get("records_per_layer")
        if args.dp_num_records is not None:
            n_records = int(args.dp_num_records)
        elif recs:
            n_records = int(max(recs))
        elif n_samples:
            n_records = int(n_samples)
        else:
            sys.exit("[err] --dp_epsilon needs N (meta records_per_layer / "
                     "num_samples, or --dp_num_records).")

        # Partitioned collection → parallel composition, per-row sensitivity.
        part = bool(meta.get("partition_per_layer")) and args.dp_num_records is None
        rpl = recs if (part and recs and len(recs) == L) else None
        if part and rpl is None:
            print("[warn] partition_per_layer=True but records_per_layer is "
                  "missing/mismatched; falling back to the concatenated bound.")

        res = dp_histogram(
            hist, L, n_records, args.dp_epsilon,
            mechanism=args.dp_mechanism, target_delta=args.dp_delta,
            m_per_layer=m_per_layer, seed=args.dp_seed, records_per_layer=rpl,
        )
        noisy       = res["noisy"]
        sensitivity = res["sensitivity"]
        scale       = res["scale"]
        is_lap      = res["mechanism"] == "laplace"

        out_path = args.dp_out or (
            os.path.splitext(args.npy_path)[0]
            + f".dp_{args.dp_mechanism}_eps{args.dp_epsilon}.npy"
        )
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.save(out_path, noisy)

        # Per-layer block: noisy (DP-safe) line on top, clean (ground truth)
        # line right below. Lets you eyeball the rank perturbation at this
        # (eps, N) by comparing the two arrays side by side. The trainer's
        # layer-wise selection S_l = TopK(h_tilde_l) reads dp_expert_ids.
        L_ = noisy.shape[0]
        _layer_idx = meta.get("layer_index", list(range(L_)))
        _routers   = meta.get("router_module", [""] * L_)

        ranking_per_layer = []
        for row in range(L_):
            layer_id = int(_layer_idx[row]) if row < len(_layer_idx) else row
            router_nm = _routers[row] if row < len(_routers) else ""

            noisy_row = noisy[row]
            dp_order = np.argsort(-noisy_row)

            clean_row = hist[row]
            clean_order = np.argsort(-clean_row)

            ranking_per_layer.append({
                "layer": layer_id,
                "router_module": router_nm,
                "dp_expert_ids":    [int(e) for e in dp_order],
                "dp_counts":        [float(noisy_row[e]) for e in dp_order],
                "clean_expert_ids": [int(e) for e in clean_order],
                "clean_counts":     [float(clean_row[e]) for e in clean_order],
            })

        def _num(v):
            return float(v) if rpl is None else [float(x) for x in np.atleast_1d(v)]

        mech_label = "Laplace" if is_lap else "Gaussian"
        dp_meta = dict(meta)
        dp_meta.update({
            "source_npy":          args.npy_path,
            "dp_mechanism":        (f"{mech_label} (one-shot, per-layer parallel "
                                    f"composition)" if rpl is not None
                                    else f"{mech_label} (one-shot)"),
            "dp_epsilon":          float(args.dp_epsilon),
            "dp_delta":            0.0 if is_lap else float(args.dp_delta),
            "dp_num_layers":       int(L),
            "dp_num_records":      int(n_records),
            "dp_norm":             "L1" if is_lap else "L2",
            "dp_sensitivity":      _num(sensitivity),
            "dp_laplace_scale":    _num(scale) if is_lap else None,
            "dp_noise_multiplier": (None if is_lap else float(res["sigma_sel"])),
            "dp_noise_std":        _num(res["noise_std"]),
            "dp_m_per_layer":      (None if is_lap else [int(x) for x in m_per_layer]),
            "dp_seed":             args.dp_seed,
            "ranking_per_layer":   ranking_per_layer,
        })
        dp_meta_path = os.path.splitext(out_path)[0] + ".meta.json"
        dp_meta_text = _collapse_numeric_arrays(json.dumps(dp_meta, indent=2))
        with open(dp_meta_path, "w") as f:
            f.write(dp_meta_text)

        print()
        print("=" * 72)
        print(f"[DP] {mech_label}  eps={args.dp_epsilon}  "
              f"delta={'0 (pure eps-DP)' if is_lap else args.dp_delta}  "
              f"L={L}  N={n_records}"
              + ("" if is_lap
                 else f"  m_per_layer={sorted(set(int(x) for x in m_per_layer))}"))
        if not is_lap:
            print(f"     sigma_sel (opacus, steps=1, sample_rate=1.0) "
                  f"= {res['sigma_sel']:.6f}")
        if rpl is None:
            formula = "2L/N" if is_lap else "sqrt(2*sum_l 1/m_l)/N"
            norm = "L1" if is_lap else "L2"
            print(f"     Delta_sel ({norm}) = {formula} = {sensitivity:.6e}")
            if is_lap:
                print(f"     laplace scale b = Delta_sel/eps = {scale:.6e}  "
                      f"(std = sqrt(2)*b = {res['noise_std']:.6e})")
            else:
                print(f"     noise_std = sigma_sel * Delta_sel = {scale:.6e}")
        else:
            formula = "2/N_l" if is_lap else "sqrt(2/m_l)/N_l"
            print(f"     parallel composition: Delta_l = {formula}  "
                  f"min={np.min(sensitivity):.3e} max={np.max(sensitivity):.3e}")
            label = "laplace scale b" if is_lap else "noise_std"
            print(f"     {label} per layer: min={np.min(scale):.3e} "
                  f"max={np.max(scale):.3e}")
        print(f"     wrote noised hist -> {out_path}")
        print(f"     wrote DP meta     -> {dp_meta_path}")


if __name__ == "__main__":
    main()


# python examples/inspect_expert_hist.py \
#     logs/SST2/expert_hist_record_k4_r1.npy \
#     --dp_epsilon 1.0 --dp_delta 1e-5 --dp_seed 42
