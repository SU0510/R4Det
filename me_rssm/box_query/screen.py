"""Four-arm fixed-subset screen; shared source extraction, NOT formal evidence.

Train/calibration caches retain raw feature grids, not fixed sampled tokens.
Validation is online and source-only once per frame for all four readers.
"""
import copy
import math
import random
import time
import torch

MODES = ("geometry", "quality")


def screen_manifest(manifest, split, plan):
    expected = sorted(split["screen_fit"] + split["screen_calibration"])
    if (manifest["split"] != "train" or manifest["full_dataset"] or
            not manifest.get("screen_subset") or manifest["indices"] != expected or
            len(split["screen_fit"]) != plan["screen"]["fit_frames"] or
            len(split["screen_calibration"]) != plan["screen"]["calibration_frames"]):
        raise RuntimeError("not the exact pre-registered screening subset")
    for item in manifest["files"]:
        if item["sample_id"] != split["frame_ids"][item["index"]]:
            raise RuntimeError("screen frame provenance mismatch")


def record_inputs(record, obs, device):
    mask = (record["labels"] == 2) | (record["labels"] == 3)
    return (record["boxes"][mask].to(device), record["scores"][mask].to(device),
            record["labels"][mask].to(device), obs,
            record["gt_boxes"].to(device), record["gt_labels"].to(device))


def train_step(reader, optimizer, inputs, clip):
    boxes, scores, labels, obs, gt, gt_labels = inputs
    optimizer.zero_grad(set_to_none=True)
    result = reader(boxes, scores, labels, obs)
    losses = reader.loss(result, boxes, labels, gt, gt_labels)
    loss = sum(losses.values())
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite screening loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(reader.parameters(), clip)
    if not torch.isfinite(norm):
        raise RuntimeError("nonfinite screening gradient")
    optimizer.step()
    return {key: float(value.detach()) for key, value in losses.items()}


def add_stats(total, values):
    for key, value in values.items():
        total[key] = total.get(key, 0.) + value


def selected_outputs(result, record, margin):
    original = record["boxes"]
    mask = (record["labels"] == 2) | (record["labels"] == 3)
    outputs = {}
    for mode in MODES:
        chosen = result["boxes"].detach().cpu()
        if mode == "quality":
            use = (result["refined_quality"] > result["original_quality"] + margin).detach().cpu()
            chosen = torch.where(use[:, None], chosen, original[mask])
        new = original.clone()
        new[mask] = chosen
        if not torch.equal(new[~mask], original[~mask]):
            raise RuntimeError("protected class was modified")
        if not torch.equal(new[:, [0, 1, 6]], original[:, [0, 1, 6]]):
            raise RuntimeError("fixed xy/yaw contract violated")
        outputs[mode] = new
    return outputs


def summarize(curves, arms, window, api, epoch_key="screen_epoch", history=None):
    """All recorded-val peaks; never invent AP for unmeasured epochs."""
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for mode in MODES:
            recorded = [r for r in curves if r.get("metrics") is not None]
            rows = [r for r in recorded if window[0] <= r[epoch_key] <= window[1]]
            if not rows:
                raise RuntimeError("no measured validation epoch in comparison window")
            all_recorded = [r for r in (history if history is not None else curves) if r.get("metrics") is not None]
            peak = max(all_recorded, key=lambda r: api.main_ap(r["metrics"][arm][mode]))
            saved_peak = max(recorded, key=lambda r: api.main_ap(r["metrics"][arm][mode]))
            summary[arm][mode] = dict(
                window=[r[epoch_key] for r in rows], n=len(rows),
                window_metrics={k: sum(r["metrics"][arm][mode][k] for r in rows)/len(rows)
                                for k in rows[0]["metrics"][arm][mode]},
                all_recorded_val_peak=dict(value=api.main_ap(peak["metrics"][arm][mode]),
                                          **{epoch_key: peak[epoch_key]}),
                best_saved=dict(value=api.main_ap(saved_peak["metrics"][arm][mode]),
                                **{epoch_key: saved_peak[epoch_key]}))
    return summary


def validate_online(model, readers, dataset, args, plan, api, core, epoch, reference, device="cuda"):
    outputs = {a: {m: [] for m in MODES} for a in readers}
    diagnostics = {a: {m: {} for m in MODES} for a in readers}
    static = []
    with torch.no_grad():
        for index in range(len(dataset)):
            data = api.batch_for(dataset, index)
            baseline, observed = api.observe(model, data)
            record = api.sample_record(dataset, index, baseline, data=data)
            if reference is not None and not all(torch.equal(record[k], reference[index][k])
                                                for k in ("boxes", "scores", "labels")):
                raise RuntimeError("online frozen source predictions changed across screening epochs")
            static.append(record)
            # Identical feature precision to the FP16 cache; FP32 geometry stays intact.
            obs = dict(bev=observed["bev"][0].detach().half().float(),
                       img_feats=[f[0].detach().half().float() for f in observed["img_feats"]],
                       points=observed["points"][0].detach().float(),
                       lidar2img=observed["lidar2img"][0].detach().float(),
                       image_hw=observed["image_hw"])
            inputs = record_inputs(record, obs, device)
            for arm, reader in readers.items():
                result = reader(*inputs[:4])
                for mode, boxes in selected_outputs(result, record, plan["quality_margin"]).items():
                    outputs[arm][mode].append(boxes)
                    stats = core.geometry_diagnostics(record["boxes"], boxes, record["labels"],
                        record["gt_boxes"], record["gt_labels"], obs["points"].cpu())
                    for group, values in stats.items():
                        target = diagnostics[arm][mode].setdefault(group, {})
                        add_stats(target, values)
            if index % 100 == 0:
                print("screen val", epoch, index+1, "/", len(dataset), flush=True)
    baseline_ap = api.evaluate(dataset, api.official_predictions(static), args.out / ("S_ep%d_base" % epoch))
    if abs(api.main_ap(baseline_ap)-plan["expected_source_overall_3d"]) > plan["source_ap_tolerance"]:
        raise RuntimeError("online source AP does not reproduce registered source checkpoint")
    metrics = {a: {m: api.evaluate(dataset, api.official_predictions(static, boxes),
                      args.out / ("S_ep%d_%s_%s" % (epoch, a, m)))
                   for m, boxes in outputs[a].items()} for a in readers}
    return metrics, diagnostics, baseline_ap, static


def run(args, plan, api):
    p = api.protocol
    p.validate_gate(args.gate, args.plan)
    api.gpu_guard(args.gpu)
    core = api.standalone("reader")
    api.seed_all(plan["seed"])
    manifest = api.load_manifest(args.screen_cache, args.plan, "features", full=False)
    split = p.read_json(api.ROOT / plan["split_file"])
    screen_manifest(manifest, split, plan)
    if args.out.exists() and not args.resume:
        raise RuntimeError("screen output exists; require explicit checkpoint resume")
    args.out.mkdir(parents=True, exist_ok=True)
    p.archive_status(args.out)
    cache_hash = p.sha256(args.screen_cache / "manifest.json")
    by_index = {item["index"]: item for item in manifest["files"]}
    # Clone exactly one initialization for all arms (including disabled modules).
    initial = core.BoxQueryReader(**plan["reader"])
    readers = {arm: copy.deepcopy(initial).cuda() for arm in plan["screen"]["arms"]}
    for arm, reader in readers.items():
        reader.use_image = arm in ("image", "both")
        reader.use_radar = arm in ("radar", "both")
    optimizers = {a: torch.optim.AdamW(r.parameters(), lr=plan["optimizer"]["lr"],
                                      weight_decay=plan["optimizer"]["weight_decay"])
                  for a, r in readers.items()}
    start = 1
    curve_path = args.out / "curve.json"
    curves = p.read_json(curve_path) if args.resume else []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu")
        if (saved["plan_sha256"] != p.sha256(args.plan) or saved["cache_sha256"] != cache_hash or
                saved["source_parameter_sha256"] != plan["expected_source_parameter_sha256"] or
                saved["regime"] != "screen"):
            raise RuntimeError("screen resume provenance mismatch")
        for arm in readers:
            readers[arm].load_state_dict(saved["readers"][arm])
            optimizers[arm].load_state_dict(saved["optimizers"][arm])
        start = saved["screen_epoch"] + 1
    curves = p.resume_curve(curves,start,args.out,"screen_epoch")
    if [r["screen_epoch"] for r in curves] != list(range(1, start)):
        raise RuntimeError("screen resume curve/checkpoint coverage mismatch")
    source, _ = api.source_model(plan, args.out, cuda=True)
    val = api.dataset_for(plan, "val")
    source.eval()
    if args.resume:
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    reference, baseline = None, None
    started = time.time()
    for epoch in range(start, plan["screen"]["epochs"]+1):
        fit_losses = {a: {} for a in readers}
        calibration_losses = {a: {} for a in readers}
        lr = plan["optimizer"]["lr"] * (.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/plan["screen"]["epochs"])))
        for arm in readers:
            readers[arm].train()
            optimizers[arm].param_groups[0]["lr"] = lr
        indices = list(split["screen_fit"])
        random.Random(plan["seed"]+epoch).shuffle(indices)
        for index in indices:
            record = api.load_record(args.screen_cache, by_index[index])
            obs = api.to_device(record["observation"], "cuda")
            inputs = record_inputs(record, obs, "cuda")
            for arm in readers:
                add_stats(fit_losses[arm], train_step(readers[arm], optimizers[arm], inputs,
                                                     plan["optimizer"]["grad_clip"]))
        for reader in readers.values():
            reader.eval()
        with torch.no_grad():
            for index in split["screen_calibration"]:
                record = api.load_record(args.screen_cache, by_index[index])
                inputs = record_inputs(record, api.to_device(record["observation"], "cuda"), "cuda")
                for arm, reader in readers.items():
                    result = reader(*inputs[:4])
                    losses = reader.loss(result, inputs[0], inputs[2], inputs[4], inputs[5])
                    add_stats(calibration_losses[arm], {k: float(v) for k, v in losses.items()})
        metrics, diagnostics = None, None
        if epoch in plan["screen"]["val_epochs"]:
            metrics, diagnostics, baseline, reference = validate_online(
                source, readers, val, args, plan, api, core, epoch, reference)
            if api.tensor_digest(source) != plan["expected_source_parameter_sha256"]:
                raise RuntimeError("screening altered frozen source tensors")
            p.write_json(args.out / "baseline_ap.json", baseline)
        curves.append(dict(screen_epoch=epoch, metrics=metrics, geometry_proxy_diagnostics=diagnostics,
            fit_losses={a: {k: v/len(split["screen_fit"]) for k, v in d.items()} for a, d in fit_losses.items()},
            calibration_losses={a: {k: v/len(split["screen_calibration"]) for k, v in d.items()}
                                for a, d in calibration_losses.items()}, lr=lr, elapsed_seconds=time.time()-started))
        p.write_json(curve_path, curves)
        saved = dict(readers={a: r.state_dict() for a,r in readers.items()},
                     optimizers={a: o.state_dict() for a,o in optimizers.items()}, screen_epoch=epoch,
                     source_epoch=plan["source_epoch"], plan_sha256=p.sha256(args.plan),
                     source_parameter_sha256=plan["expected_source_parameter_sha256"], cache_sha256=cache_hash,
                     regime="screen", rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        temporary = args.out / "checkpoint.tmp"
        torch.save(saved, temporary)
        temporary.replace(args.out / ("screen_epoch_%d.pth" % epoch))
        print("screen epoch", epoch, "AP", None if metrics is None else
              {a: api.main_ap(metrics[a]["geometry"]) for a in readers}, flush=True)
    summary = summarize(curves, readers, plan["comparison_window"], api, history=p.recorded_curves(args.out,curves))
    if baseline is None:  # Explicit resume of an already-complete run.
        baseline = p.read_json(args.out / "baseline_ap.json")
    effect = {}
    for arm in readers:
        primary = summary[arm]["geometry"]["window_metrics"]
        delta = {k: primary[k]-baseline[k] for k in primary}
        passed = (api.main_ap(primary)-api.main_ap(baseline) >= plan["target_overall_gain"] and
                  all(delta["pts_bbox/KITTI/"+c+"_3D_moderate_strict"] >= 0 for c in ("Car", "Truck")) and
                  all(abs(delta["pts_bbox/KITTI/"+c+"_3D_moderate_strict"]) <= plan["source_ap_tolerance"]
                      for c in ("Pedestrian", "Cyclist")))
        effect[arm] = dict(primary_window_delta=delta, effect_gate_passed=passed)
    p.write_json(args.out / "summary.json", dict(regime="screen", arms=summary, effect=effect,
        caveat="Fixed 432-frame fit/112-frame train calibration; S_ep, NOT full-data R_ep or multi-seed proof. "
               "Source D_ep16 is one static paired reference, not five independent samples. "
               "Only S_ep12-16 measured; peak ranges over all recorded validation epochs."))
    p.write_json(args.out / "FINISHED.json", dict(exit_ok=True, plan_sha256=p.sha256(args.plan),
        regime="screen", effect_gate_passed={a: d["effect_gate_passed"] for a,d in effect.items()},
        last_screen_epoch=plan["screen"]["epochs"], elapsed_seconds=time.time()-started))
