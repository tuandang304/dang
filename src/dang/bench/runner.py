"""Benchmark runner (cfg.protocol == "bench").

cfg.bench_model == ""         build and audit the cohorts only (no GPU work)
cfg.bench_model in RECIPES    train with the official recipe (dang/bench/recipes.py), fp32, final-epoch weights
cfg.bench_model == "dang"     train the configured DANG model with its own recipe, final EMA weights (no val split)

Seeds are spread over all visible GPUs (one forked worker per GPU, e.g. Kaggle's 2x T4).
"""

import copy
import json
import multiprocessing as mp
import os
import random
import subprocess
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

from dang.bench.data import lesion_size_breakdown, per_domain_counts, prepare_bench

KEY_METRICS = ["dice_native", "iou_native", "mdice_tb", "miou_tb", "recall_native", "precision_native", "hd95",
               "boundary_f1"]


def _n_gpus() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(1 for line in out.splitlines() if line.startswith("GPU "))
    except Exception:
        return 0


def _out_dir() -> Path:
    p = Path(os.environ.get("ORX_OUTPUT_DIR", "outputs"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _emit_per_image(model_name: str, seed: int, cohort: str, records: list[dict], chunk: int = 120):
    for i in range(0, len(records), chunk):
        recs = [{"u": r["uid"], "dn": round(r["dice_native"], 3), "tb": round(r["mdice_tb"], 3),
                 "in": round(r["iou_native"], 3), "rc": round(r["recall_native"], 3), "hd": round(r["hd95"], 2)}
                for r in records[i:i + chunk]]
        print("BENCH_PER_IMAGE: " + json.dumps({"model": model_name, "seed": seed, "cohort": cohort,
                                                 "chunk": i // chunk, "recs": recs}), flush=True)


def run_one_seed(cfg, seed: int, data: dict, gpu_tag: str, rank: int = 0, world: int = 1) -> dict | None:
    import torch
    from dang.bench.evaluate import evaluate_cohort, summarize
    from dang.bench.recipes import RECIPES, train_official

    def log(msg):
        if rank == 0:
            print(f"[{gpu_tag}|{cfg.bench_model}|seed {seed}] {msg}", flush=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    nw = int(getattr(cfg, "bench_num_workers", 2))
    t0 = time.time()

    if cfg.bench_model in RECIPES:
        recipe = RECIPES[cfg.bench_model]
        model = recipe.build().to(device)
        if world > 1:
            from torch.nn.parallel import DistributedDataParallel as DDP
            model = DDP(torch.nn.SyncBatchNorm.convert_sync_batchnorm(model),
                        device_ids=[rank] if device.type == "cuda" else None)
        model = train_official(recipe, model, data["train"], device, log, num_workers=nw,
                               amp=bool(getattr(cfg, "bench_official_amp", False)), world=world, rank=rank,
                               seed=seed, ckpt_path=_out_dir() / f"ckpt_{cfg.bench_model}_seed{seed}.pt",
                               resume_path=getattr(cfg, "bench_resume_ckpt", "").format(seed=seed),
                               stop_hours=cfg.bench_stop_hours)
        if model is None:                                                      # session limit; the checkpoint is saved
            return None
        if world > 1:
            model = model.module
            if rank != 0:
                return None                                                # rank 0 alone evaluates
        logits_fn, amp_dtype = recipe.test_logits, None                     # official code runs fp32
    elif cfg.bench_model == "dang":
        from torch.utils.data import DataLoader
        from dang.data import MedicalSegDataset
        from dang.train import build_model, get_amp_config, train_and_select_best
        amp_dtype, use_scaler = get_amp_config(device)
        model = build_model(cfg).to(device)
        ema = copy.deepcopy(model).to(device)
        ema.eval()
        g = torch.Generator()
        g.manual_seed(seed)
        loader = DataLoader(MedicalSegDataset(data["train"], img_size=cfg.img_size, is_train=True),
                            batch_size=cfg.batch_size, shuffle=True, num_workers=nw, pin_memory=True,
                            drop_last=True, generator=g)
        log(f"DANG recipe: epochs={cfg.bench_dang_epochs} warmup={cfg.warmup_epochs} batch={cfg.batch_size} "
            f"amp={amp_dtype} amp_mix={getattr(cfg, 'amp_mix_prob', 0.0)} final EMA weights")
        model, _, _ = train_and_select_best(model, ema, loader, None, cfg, device, amp_dtype=amp_dtype,
                                            use_scaler=use_scaler, epochs=cfg.bench_dang_epochs,
                                            warmup_epochs=cfg.warmup_epochs, tag=f"{gpu_tag} DANG seed {seed}")
        logits_fn = lambda out: out["logits"]
    else:
        raise ValueError(f"unknown bench_model {cfg.bench_model!r}")
    train_min = (time.time() - t0) / 60.0
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    log(f"trained in {train_min:.1f} min | params={params_m:.2f}M")

    out = _out_dir()
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
               out / f"weights_{cfg.bench_model}_seed{seed}_fp16.pth")
    dump_zip = None
    if getattr(cfg, "bench_dump_seed", None) == seed:
        dump_zip = zipfile.ZipFile(out / f"pred_masks_{cfg.bench_model}_seed{seed}.zip", "w", zipfile.ZIP_DEFLATED)

    summary = {"model": cfg.bench_model, "variant": cfg.variant_name, "seed": seed, "train_minutes": round(train_min, 2),
               "params_m": round(params_m, 3), "manifest": data["audit"]["manifest_sha256_16"], "cohorts": {}}
    for cohort, samples in data["cohorts"].items():
        te = time.time()
        recs = evaluate_cohort(model, samples, logits_fn, device, amp_dtype=amp_dtype,
                               dump=(dump_zip, cohort) if dump_zip is not None else None,
                               num_workers=nw)
        summ = summarize(recs)
        summary["cohorts"][cohort] = summ
        m = summ["macro"]
        log(f"[{cohort} n={len(recs)}] Dice(native,0.5)={summ['micro']['dice_native']:.2f} "
            f"(macro {m['dice_native']:.2f}) | toolbox mDice={summ['micro']['mdice_tb']:.2f} "
            f"| IoU={summ['micro']['iou_native']:.2f} | recall={summ['micro']['recall_native']:.2f} "
            f"| HD95(352)={summ['micro']['hd95']:.1f}px | {time.time() - te:.0f}s")
        _emit_per_image(cfg.bench_model, seed, cohort, recs)
    if dump_zip is not None:
        dump_zip.close()
        log(f"PRED_MASK_DUMP {dump_zip.filename}")
    print(f"BENCH_SEED_SUMMARY_JSON:{seed}: " + json.dumps(summary), flush=True)
    with open(out / f"bench_summary_{cfg.bench_model}_seed{seed}.json", "w") as f:
        json.dump(summary, f)
    return summary


def _ddp_worker(rank: int, world: int, seed: int, cfg, data: dict, port: int):
    import torch
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    try:
        run_one_seed(cfg, seed, data, f"ddp{world}", rank=rank, world=world)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
    finally:
        dist.destroy_process_group()


def _run_ddp(cfg, seed: int, data: dict, world: int):
    """One official-recipe seed split over `world` GPUs (fork: CUDA is not initialised in this process)."""
    ctx = mp.get_context("fork")
    port = 29500 + seed
    procs = [ctx.Process(target=_ddp_worker, args=(r, world, seed, cfg, data, port)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    bad = [p.exitcode for p in procs if p.exitcode != 0]
    if bad:
        raise RuntimeError(f"DDP worker(s) failed with exit codes {bad}")


def _worker(gpu: int, seeds: list[int], cfg, data: dict):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        for seed in seeds:
            run_one_seed(cfg, seed, data, f"gpu{gpu}")
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


def _aggregate(cfg, summaries: list[dict]):
    agg = {"model": cfg.bench_model, "variant": cfg.variant_name, "seeds": [s["seed"] for s in summaries], "cohorts": {}}
    for cohort in summaries[0]["cohorts"]:
        row = {}
        for level in ("micro", "macro"):
            for k in KEY_METRICS:
                vals = [s["cohorts"][cohort][level][k] for s in summaries if k in s["cohorts"][cohort][level]]
                if vals:
                    row[f"{level}_{k}_mean"] = round(float(np.mean(vals)), 3)
                    row[f"{level}_{k}_sd"] = round(float(np.std(vals, ddof=1)), 3) if len(vals) > 1 else 0.0
        agg["cohorts"][cohort] = row
    print("BENCH_AGG_JSON: " + json.dumps(agg), flush=True)
    print("\n" + "=" * 100)
    print(f"{cfg.bench_model} | seeds {agg['seeds']} | mean (sd) over seeds")
    print(f"{'cohort':<20}{'Dice@0.5 micro':>18}{'Dice@0.5 macro':>18}{'toolbox mDice':>18}{'IoU':>14}{'recall':>14}")
    for c, r in agg["cohorts"].items():
        print(f"{c:<20}{r['micro_dice_native_mean']:>11.2f} ({r['micro_dice_native_sd']:.2f})"
              f"{r['macro_dice_native_mean']:>11.2f} ({r['macro_dice_native_sd']:.2f})"
              f"{r['micro_mdice_tb_mean']:>11.2f} ({r['micro_mdice_tb_sd']:.2f})"
              f"{r['micro_iou_native_mean']:>14.2f}{r['micro_recall_native_mean']:>14.2f}")
    print("=" * 100, flush=True)


def main_bench(cfg):
    seeds = list(cfg.bench_seeds)
    print("=" * 100)
    print(f"SOTA benchmark | Variant: {cfg.variant_name} | model: {cfg.bench_model or '(data audit only)'} | seeds {seeds}")
    print(f"Effective Config: {json.dumps(cfg.to_dict(), sort_keys=True)}")
    print("=" * 100, flush=True)

    data = prepare_bench(include_polypdb=cfg.bench_polypdb)
    audit = data["audit"]
    audit["cohort_counts"] = {c: len(v) for c, v in data["cohorts"].items()}
    audit["cohort_domains"] = {c: per_domain_counts(v) for c, v in data["cohorts"].items()}
    print("BENCH_AUDIT_JSON: " + json.dumps(audit), flush=True)
    print(f"BENCH_MANIFEST_SHA256_16: {audit['manifest_sha256_16']}", flush=True)
    if not cfg.bench_model:
        sizes = {c: lesion_size_breakdown(v) for c, v in data["cohorts"].items()}
        print("BENCH_LESION_AREA_PCT_JSON: " + json.dumps(sizes), flush=True)
        with open(_out_dir() / "bench_manifest.json", "w") as f:
            json.dump({"audit": audit, "lesion_area_pct": sizes, "manifest": data["manifest"]}, f)
        print("Data audit finished; no model trained.", flush=True)
        return

    n_gpu = _n_gpus()
    print(f"Visible GPUs: {n_gpu}", flush=True)
    out = _out_dir()
    from dang.bench.recipes import RECIPES
    if getattr(cfg, "bench_ddp", False) and n_gpu >= 2 and len(seeds) == 1 and cfg.bench_model in RECIPES:
        _run_ddp(cfg, seeds[0], data, n_gpu)
    elif n_gpu >= 2 and len(seeds) > 1:
        parts = [seeds[i::n_gpu] for i in range(n_gpu)]
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=_worker, args=(g, part, cfg, data)) for g, part in enumerate(parts) if part]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"benchmark worker(s) failed with exit codes {bad}")
    else:
        for seed in seeds:
            run_one_seed(cfg, seed, data, "gpu0" if n_gpu else "cpu")

    if not all((out / f"bench_summary_{cfg.bench_model}_seed{s}.json").exists() for s in seeds):
        print("SESSION_END: training not finished; resume from the checkpoints", flush=True)
        return
    summaries = [json.load(open(out / f"bench_summary_{cfg.bench_model}_seed{s}.json")) for s in seeds]
    _aggregate(cfg, summaries)
