"""Prepare, train, and evaluate direction-focused Shi/Kronos experiments."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import TIMEFRAMES, build_balanced_samples, class_positive_weight
from .model import BSQKlineTokenizer, CoarseFinePredictor, predictor_loss


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    config["_config_path"] = str(path.resolve())
    config["_config_sha256"] = _sha256(path)
    code_root = Path(__file__).resolve().parent
    code_hashes = {name: _sha256(code_root / name) for name in ("data.py", "model.py", "run.py")}
    config["_source_code_sha256"] = code_hashes
    config["_code_sha256"] = hashlib.sha256(
        json.dumps(code_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return config


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device() -> tuple[torch.device, str]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps"), "Apple MPS"
    return torch.device("cpu"), "CPU"


def _run_root(config: dict[str, Any]) -> Path:
    return Path(config["run_root"]).expanduser().resolve()


def _save_sample_split(
    split_dir: Path,
    arrays: dict[str, np.ndarray],
    metadata: list[dict[str, Any]],
    report: dict[str, Any],
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    output = split_dir / "samples.npz"
    temporary = split_dir / "samples.partial.npz"
    np.savez_compressed(
        temporary,
        windows=arrays["windows"].astype(np.float16),
        market_ids=arrays["market_ids"],
        timeframe_ids=arrays["timeframe_ids"],
        direction_targets=arrays["direction_targets"],
    )
    os.replace(temporary, output)
    metadata_path = split_dir / "sample_ids.jsonl"
    metadata_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in metadata),
        encoding="utf-8",
    )
    report = dict(report)
    report["sample_npz_sha256"] = _sha256(output)
    report["sample_ids_sha256"] = _sha256(metadata_path)
    report["actual_counts_by_market_timeframe_month"] = {
        key: sum(1 for row in metadata if f"{row['market']}:{row['timeframe']}:{row['month']}" == key)
        for key in sorted({f"{row['market']}:{row['timeframe']}:{row['month']}" for row in metadata})
    }
    _json_dump(split_dir / "sample_report.json", report)


def prepare(config: dict[str, Any], *, force: bool = False) -> None:
    root = _run_root(config) / "samples"
    existing = [root / name / "samples.npz" for name in ("train", "validation")]
    if not force and any(path.exists() for path in existing):
        raise FileExistsError(f"sample files already exist under {root}; pass --force to rebuild")
    if force and root.exists():
        for path in root.glob("**/*"):
            if path.is_file():
                path.unlink()
    common = config["split"]
    specs = (
        ("train", common["train_lower_utc"], common["train_upper_utc_exclusive"], config["train_sample_count"], config["seed"]),
        ("validation", common["validation_lower_utc"], common["validation_upper_utc_exclusive"], config["validation_sample_count"], config["seed"] + 100_000),
    )
    began = time.monotonic()
    for name, lower, upper, count, seed in specs:
        print(json.dumps({"event": "prepare_split_start", "split": name, "windows": count}), flush=True)
        arrays, metadata, report = build_balanced_samples(
            Path(config["data_root"]).expanduser(),
            split_name=name,
            lower_utc=lower,
            upper_utc_exclusive=upper,
            sample_count=int(count),
            context=int(config["context"]),
            seed=int(seed),
            oversample=float(config.get("sampling_oversample", 1.7)),
        )
        report["config_sha256"] = config["_config_sha256"]
        report["code_sha256"] = config["_code_sha256"]
        report["source_code_sha256"] = config["_source_code_sha256"]
        _save_sample_split(root / name, arrays, metadata, report)
        print(json.dumps({
            "event": "prepare_split_complete", "split": name,
            "windows": len(metadata), "seconds": round(time.monotonic() - began, 1),
            "source_manifest_hashes": report["manifest_sha256"],
        }, sort_keys=True), flush=True)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"sample file is missing: {path}; run the prepare command first")
    with np.load(path, allow_pickle=False) as data:
        return {name: np.asarray(data[name]) for name in data.files}


def _load_checkpoint_model(path: Path, *, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"initial Predictor checkpoint is missing: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def _load_tokenizer(config: dict[str, Any], device: torch.device) -> tuple[BSQKlineTokenizer, dict[str, Any]]:
    path = Path(config["initial_tokenizer_checkpoint"]).expanduser()
    payload = _load_checkpoint_model(path, device=torch.device("cpu"))
    saved_config = payload.get("config", {})
    tokenizer_config = {
        "feature_count": 6,
        "max_context": int(config["context"]),
        "width": int(saved_config.get("width", 256)),
        "heads": int(saved_config.get("heads", 4)),
        "layers": int(saved_config.get("layers", 4)),
        "coarse_bits": int(config["coarse_bits"]),
        "fine_bits": int(config["fine_bits"]),
        "dropout": float(saved_config.get("dropout", 0.1)),
    }
    tokenizer = BSQKlineTokenizer(**tokenizer_config)
    state = payload.get("model", payload)
    tokenizer.load_state_dict(state, strict=True)
    tokenizer.eval().to(device)
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    return tokenizer, {"config": tokenizer_config, "checkpoint_sha256": _sha256(path)}


def _tokenize_split(
    *,
    split_path: Path,
    token_path: Path,
    tokenizer: BSQKlineTokenizer,
    device: torch.device,
    batch_size: int,
    tokenizer_sha256: str,
    force: bool = False,
) -> dict[str, np.ndarray]:
    if token_path.is_file() and not force:
        with np.load(token_path, allow_pickle=False) as existing:
            metadata_hash = str(existing["tokenizer_sha256"].item())
            sample_hash = str(existing["sample_sha256"].item())
            if metadata_hash != tokenizer_sha256 or sample_hash != _sha256(split_path):
                raise ValueError(f"token cache provenance mismatch: {token_path}")
            return {key: np.asarray(existing[key]) for key in ("coarse", "fine", "market_ids", "timeframe_ids", "direction_targets")}
    data = _load_npz(split_path)
    windows = data["windows"].astype(np.float32)
    coarse_parts: list[np.ndarray] = []
    fine_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            x = torch.from_numpy(windows[start : start + batch_size]).to(device)
            coarse, fine = tokenizer.encode(x)
            coarse_parts.append(coarse.cpu().numpy().astype(np.uint16))
            fine_parts.append(fine.cpu().numpy().astype(np.uint16))
    coarse_all = np.concatenate(coarse_parts, axis=0)
    fine_all = np.concatenate(fine_parts, axis=0)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = token_path.with_suffix(".partial.npz")
    np.savez_compressed(
        temporary,
        coarse=coarse_all,
        fine=fine_all,
        market_ids=data["market_ids"],
        timeframe_ids=data["timeframe_ids"],
        direction_targets=data["direction_targets"],
        tokenizer_sha256=np.asarray(tokenizer_sha256),
        sample_sha256=np.asarray(_sha256(split_path)),
    )
    os.replace(temporary, token_path)
    return {
        "coarse": coarse_all,
        "fine": fine_all,
        "market_ids": data["market_ids"],
        "timeframe_ids": data["timeframe_ids"],
        "direction_targets": data["direction_targets"],
    }


def _new_predictor(arch: dict[str, Any], config: dict[str, Any]) -> CoarseFinePredictor:
    return CoarseFinePredictor(
        coarse_bits=int(config["coarse_bits"]),
        fine_bits=int(config["fine_bits"]),
        max_context=int(config["context"]),
        width=int(arch["width"]),
        heads=int(arch["heads"]),
        layers=int(arch["layers"]),
        dropout=float(config["dropout"]),
        num_markets=2,
        num_timeframes=8,
    )


def _load_baseline_initial_state(config: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    baseline_arch = config["models"]["baseline"]
    _seed(int(config["seed"]))
    model = _new_predictor(baseline_arch, config)
    pretrained_path = Path(config["initial_predictor_checkpoint"]).expanduser()
    payload = _load_checkpoint_model(pretrained_path, device=torch.device("cpu"))
    pretrained_state = payload.get("model", payload)
    missing, unexpected = model.load_state_dict(pretrained_state, strict=False)
    allowed_missing = {
        "market_embedding.weight", "timeframe_embedding.weight",
        "direction_head.weight", "direction_head.bias",
    }
    if set(missing) != allowed_missing or unexpected:
        raise ValueError(f"initial Predictor checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return copy.deepcopy(model.state_dict()), {
        "path": str(pretrained_path), "sha256": _sha256(pretrained_path),
        "missing_new_direction_conditioning": sorted(missing),
        "source_config": payload.get("config", {}),
    }


def _reset_new_encoder_layer(layer: torch.nn.TransformerEncoderLayer) -> None:
    if layer.self_attn.in_proj_weight is not None:
        torch.nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
    if layer.self_attn.in_proj_bias is not None:
        torch.nn.init.zeros_(layer.self_attn.in_proj_bias)
    torch.nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)
    if layer.self_attn.out_proj.bias is not None:
        torch.nn.init.zeros_(layer.self_attn.out_proj.bias)
    for linear in (layer.linear1, layer.linear2):
        torch.nn.init.xavier_uniform_(linear.weight)
        if linear.bias is not None:
            torch.nn.init.zeros_(linear.bias)
    for norm in (layer.norm1, layer.norm2):
        if norm.elementwise_affine:
            torch.nn.init.ones_(norm.weight)
            torch.nn.init.zeros_(norm.bias)


def _expand_state(source_state: dict[str, torch.Tensor], target: CoarseFinePredictor, old_layers: int) -> None:
    for layer in target.decoder.stack.layers[old_layers:]:
        _reset_new_encoder_layer(layer)
    target_state = target.state_dict()
    for name, source in source_state.items():
        destination = target_state.get(name)
        if destination is None:
            continue
        source = source.to(dtype=destination.dtype)
        if name.endswith("self_attn.in_proj_weight"):
            old_width = source.shape[1]
            new_width = destination.shape[1]
            old_chunk = source.shape[0] // 3
            new_chunk = destination.shape[0] // 3
            with torch.no_grad():
                for section in range(3):
                    destination[
                        section * new_chunk : section * new_chunk + old_chunk, :old_width
                    ].copy_(source[section * old_chunk : (section + 1) * old_chunk, :])
        elif name.endswith("self_attn.in_proj_bias"):
            old_width = source.numel() // 3
            new_width = destination.numel() // 3
            with torch.no_grad():
                for section in range(3):
                    destination[section * new_width : section * new_width + old_width].copy_(
                        source[section * old_width : (section + 1) * old_width]
                    )
        else:
            slices = tuple(slice(0, min(old, new)) for old, new in zip(source.shape, destination.shape, strict=True))
            with torch.no_grad():
                destination[slices].copy_(source[slices])
    target.load_state_dict(target_state, strict=True)


def _make_initial_model(
    name: str,
    config: dict[str, Any],
    baseline_state: dict[str, torch.Tensor],
) -> CoarseFinePredictor:
    arch = config["models"][name]
    _seed(int(config["seed"]) + (0 if name == "baseline" else 701))
    model = _new_predictor(arch, config)
    if name == "baseline":
        model.load_state_dict(baseline_state, strict=True)
    else:
        _expand_state(baseline_state, model, old_layers=int(config["models"]["baseline"]["layers"]))
    return model


def _save_training_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _direction_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float | int]:
    valid = targets != 0
    if not bool(valid.any()):
        return {"count": 0, "accuracy": float("nan"), "balanced_accuracy": float("nan"), "direction_bce": float("nan")}
    selected_logits = logits[valid].float()
    selected_targets = targets[valid] > 0
    predicted = selected_logits >= 0
    accuracy = float((predicted == selected_targets).float().mean().item())
    positive = selected_targets
    negative = ~selected_targets
    up_recall = float(predicted[positive].float().mean().item()) if bool(positive.any()) else float("nan")
    down_recall = float((~predicted[negative]).float().mean().item()) if bool(negative.any()) else float("nan")
    bce = torch.nn.functional.binary_cross_entropy_with_logits(selected_logits, selected_targets.float())
    return {
        "count": int(valid.sum().item()),
        "accuracy": accuracy,
        "balanced_accuracy": (up_recall + down_recall) / 2,
        "up_recall": up_recall,
        "down_recall": down_recall,
        "direction_bce": float(bce.item()),
    }


def _evaluate_epoch(
    model: CoarseFinePredictor,
    data: dict[str, np.ndarray],
    *,
    batch_size: int,
    device: torch.device,
    direction_weight: float,
    pos_weight: torch.Tensor,
    mixed_precision: bool,
) -> dict[str, Any]:
    model.eval()
    totals: dict[str, float] = {}
    direction_logits_parts: list[torch.Tensor] = []
    direction_target_parts: list[torch.Tensor] = []
    total_samples = 0
    with torch.inference_mode():
        for start in range(0, len(data["coarse"]), batch_size):
            stop = start + batch_size
            coarse = torch.from_numpy(data["coarse"][start:stop].astype(np.int64)).to(device)
            fine = torch.from_numpy(data["fine"][start:stop].astype(np.int64)).to(device)
            market_ids = torch.from_numpy(data["market_ids"][start:stop]).to(device)
            timeframe_ids = torch.from_numpy(data["timeframe_ids"][start:stop]).to(device)
            targets = torch.from_numpy(data["direction_targets"][start:stop].astype(np.int64)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed_precision and device.type == "cuda"):
                output = model(coarse, fine, sample_coarse=False, market_ids=market_ids, timeframe_ids=timeframe_ids)
                loss, parts = predictor_loss(
                    output, coarse, fine, targets,
                    direction_weight=direction_weight,
                    direction_pos_weight=pos_weight,
                )
            weight = int(coarse.shape[0])
            total_samples += weight
            for name, value in parts.items():
                if name.startswith("direction_accuracy") or name.startswith("direction_balanced_accuracy"):
                    continue
                if torch.isfinite(value):
                    totals[name] = totals.get(name, 0.0) + float(value) * weight
            direction_logits_parts.append(output["direction_logits"].detach().float().cpu())
            direction_target_parts.append(targets.detach().cpu())
    if total_samples == 0:
        raise RuntimeError("validation set is empty")
    all_logits = torch.cat(direction_logits_parts)
    all_targets = torch.cat(direction_target_parts)
    last_metrics = _direction_metrics(all_logits[:, -1], all_targets[:, -1])
    all_metrics = _direction_metrics(all_logits[:, 1:].reshape(-1), all_targets[:, 1:].reshape(-1))
    return {
        "samples": total_samples,
        "last_bar": last_metrics,
        "all_causal_positions": all_metrics,
        "mean_losses": {name: value / total_samples for name, value in totals.items()},
    }


def _train_one(
    name: str,
    config: dict[str, Any],
    baseline_state: dict[str, torch.Tensor],
    train_data: dict[str, np.ndarray],
    validation_data: dict[str, np.ndarray],
    *,
    device: torch.device,
    device_name: str,
    pos_weight_value: float,
    resume: bool,
) -> dict[str, Any]:
    run_root = _run_root(config) / "models" / name
    checkpoint_dir = run_root / "checkpoints"
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    if not resume and (latest_path.exists() or best_path.exists()):
        raise FileExistsError(f"training output already exists: {run_root}; pass --resume or choose a new run_root")
    model = _make_initial_model(name, config, baseline_state).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        betas=(0.9, 0.95),
        weight_decay=float(config["weight_decay"]),
    )
    epochs = int(config["epochs"])
    batch_size = int(config["batch_size"])
    total_steps = max(1, math.ceil(len(train_data["coarse"]) / batch_size) * epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(config["learning_rate"]),
        total_steps=total_steps,
        pct_start=0.05,
        div_factor=10.0,
        final_div_factor=100.0,
    )
    amp_enabled = bool(config.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    best_accuracy = -math.inf
    best_balanced = -math.inf
    start_epoch = 0
    start_batch = 0
    global_step = 0
    init_payload = {
        "model": model.state_dict(),
        "config_sha256": config["_config_sha256"],
        "code_sha256": config["_code_sha256"],
        "initial_predictor_sha256": config["_initial_predictor_sha256"],
    }
    if resume and latest_path.is_file():
        saved = torch.load(latest_path, map_location=device, weights_only=False)
        if saved.get("config_sha256") != config["_config_sha256"]:
            raise ValueError("resume checkpoint config hash differs from current config")
        if saved.get("code_sha256") != config["_code_sha256"]:
            raise ValueError("resume checkpoint code hash differs from current training code")
        if saved.get("initial_predictor_sha256") != config["_initial_predictor_sha256"]:
            raise ValueError("resume checkpoint baseline provenance differs")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved.get("scaler", {}))
        start_epoch = int(saved["epoch"])
        start_batch = int(saved["batch_in_epoch"])
        global_step = int(saved["global_step"])
        best_accuracy = float(saved.get("best_validation_accuracy", -math.inf))
        best_balanced = float(saved.get("best_validation_balanced_accuracy", -math.inf))
        print(json.dumps({"event": "resume", "model": name, "epoch": start_epoch, "batch": start_batch, "step": global_step}), flush=True)
    elif resume and not latest_path.is_file():
        raise FileNotFoundError(f"cannot resume {name}; no latest checkpoint exists")

    _json_dump(run_root / "config.json", {
        "model_name": name,
        "architecture": config["models"][name],
        "context": config["context"],
        "coarse_bits": config["coarse_bits"],
        "fine_bits": config["fine_bits"],
        "direction_loss_weight": config["direction_loss_weight"],
        "direction_positive_weight": pos_weight_value,
        "epochs": epochs,
        "train_windows": len(train_data["coarse"]),
        "validation_windows": len(validation_data["coarse"]),
        "device": device_name,
        "initial_predictor_sha256": config["_initial_predictor_sha256"],
        "tokenizer_sha256": config["_tokenizer_sha256"],
        "config_sha256": config["_config_sha256"],
        "code_sha256": config["_code_sha256"],
        "source_code_sha256": config["_source_code_sha256"],
        "source_manifest_sha256": config["_source_manifest_sha256"],
    })

    checkpoint_every = int(config.get("checkpoint_every_steps", 2000))
    history_path = run_root / "epochs.jsonl"
    started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        model.train()
        permutation = np.random.default_rng(int(config["seed"]) + epoch).permutation(len(train_data["coarse"]))
        sums: dict[str, float] = {}
        batch_count = 0
        for batch_index, begin in enumerate(range(0, len(permutation), batch_size), start=1):
            if epoch == start_epoch and batch_index <= start_batch:
                continue
            indices = permutation[begin : begin + batch_size]
            coarse = torch.from_numpy(train_data["coarse"][indices].astype(np.int64)).to(device)
            fine = torch.from_numpy(train_data["fine"][indices].astype(np.int64)).to(device)
            market_ids = torch.from_numpy(train_data["market_ids"][indices]).to(device)
            timeframe_ids = torch.from_numpy(train_data["timeframe_ids"][indices]).to(device)
            direction_targets = torch.from_numpy(train_data["direction_targets"][indices].astype(np.int64)).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                output = model(
                    coarse, fine, sample_coarse=True,
                    market_ids=market_ids, timeframe_ids=timeframe_ids,
                )
                loss, parts = predictor_loss(
                    output, coarse, fine, direction_targets,
                    direction_weight=float(config["direction_loss_weight"]),
                    direction_pos_weight=pos_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            batch_count += 1
            for metric, value in parts.items():
                if torch.isfinite(value):
                    sums[metric] = sums.get(metric, 0.0) + float(value.detach().float().item())
            if global_step % checkpoint_every == 0:
                _save_training_checkpoint(latest_path, {
                    **init_payload,
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "batch_in_epoch": batch_index,
                    "global_step": global_step,
                    "best_validation_accuracy": best_accuracy,
                    "best_validation_balanced_accuracy": best_balanced,
                })
            if global_step % int(config.get("log_every_steps", 1000)) == 0:
                print(json.dumps({
                    "event": "train_progress", "model": name, "epoch": epoch + 1,
                    "step": global_step, "batch": batch_index,
                    "loss": float(loss.detach().float().item()),
                    "direction_bce": float(parts["direction_bce"].item()),
                    "direction_weighted": float(parts["direction_weighted"].item()),
                }, sort_keys=True), flush=True)

        if batch_count == 0:
            raise RuntimeError(f"epoch {epoch + 1} did not process any training batches")
        train_mean = {key: value / batch_count for key, value in sums.items()}
        validation = _evaluate_epoch(
            model, validation_data, batch_size=batch_size, device=device,
            direction_weight=float(config["direction_loss_weight"]),
            pos_weight=pos_weight, mixed_precision=amp_enabled,
        )
        accuracy = float(validation["last_bar"]["accuracy"])
        balanced = float(validation["last_bar"]["balanced_accuracy"])
        epoch_record = {
            "time_utc": datetime.now(UTC).isoformat(),
            "model": name,
            "epoch": epoch + 1,
            "global_step": global_step,
            "train": train_mean,
            "validation": validation,
            "epoch_seconds": round(time.monotonic() - started, 2),
        }
        _append_jsonl(history_path, epoch_record)
        print(json.dumps({
            "event": "epoch_validation", "model": name, "epoch": epoch + 1,
            "max_epochs": epochs, "direction_accuracy": accuracy,
            "balanced_accuracy": balanced,
            "direction_bce": validation["last_bar"]["direction_bce"],
            "token_loss": validation["mean_losses"].get("token_loss"),
            "seconds": epoch_record["epoch_seconds"],
        }, sort_keys=True), flush=True)

        improved = accuracy > best_accuracy or (accuracy == best_accuracy and balanced > best_balanced)
        if improved:
            best_accuracy = accuracy
            best_balanced = balanced
            _save_training_checkpoint(best_path, {
                **init_payload,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch + 1, "batch_in_epoch": 0,
                "global_step": global_step,
                "best_validation_accuracy": best_accuracy,
                "best_validation_balanced_accuracy": best_balanced,
            })
        _save_training_checkpoint(latest_path, {
            **init_payload,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch + 1, "batch_in_epoch": 0,
            "global_step": global_step,
            "best_validation_accuracy": best_accuracy,
            "best_validation_balanced_accuracy": best_balanced,
        })
        start_batch = 0

    report = {
        "status": "complete",
        "model": name,
        "architecture": config["models"][name],
        "epochs_completed": epochs,
        "best_epoch": int(torch.load(best_path, map_location="cpu", weights_only=False)["epoch"]),
        "best_validation_direction_accuracy": best_accuracy,
        "best_validation_direction_balanced_accuracy": best_balanced,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "best_checkpoint_sha256": _sha256(best_path),
        "initial_predictor_sha256": config["_initial_predictor_sha256"],
        "tokenizer_sha256": config["_tokenizer_sha256"],
        "code_sha256": config["_code_sha256"],
        "source_code_sha256": config["_source_code_sha256"],
    }
    _json_dump(run_root / "training_report.json", report)
    return report


def train(config: dict[str, Any], *, resume: bool = False, force_token_cache: bool = False) -> None:
    sample_root = _run_root(config) / "samples"
    train_path = sample_root / "train" / "samples.npz"
    validation_path = sample_root / "validation" / "samples.npz"
    device, device_name = _device()
    _seed(int(config["seed"]))
    tokenizer, tokenizer_meta = _load_tokenizer(config, device)
    tokenizer_sha256 = tokenizer_meta["checkpoint_sha256"]
    config["_tokenizer_sha256"] = tokenizer_sha256

    tokens_dir = _run_root(config) / "tokens"
    train_data = _tokenize_split(
        split_path=train_path, token_path=tokens_dir / "train.npz", tokenizer=tokenizer,
        device=device, batch_size=int(config.get("tokenize_batch_size", 8)),
        tokenizer_sha256=tokenizer_sha256, force=force_token_cache,
    )
    validation_data = _tokenize_split(
        split_path=validation_path, token_path=tokens_dir / "validation.npz", tokenizer=tokenizer,
        device=device, batch_size=int(config.get("tokenize_batch_size", 8)),
        tokenizer_sha256=tokenizer_sha256, force=force_token_cache,
    )
    train_sample_report = json.loads((sample_root / "train" / "sample_report.json").read_text())
    validation_sample_report = json.loads((sample_root / "validation" / "sample_report.json").read_text())
    for split_name, split_report in (("train", train_sample_report), ("validation", validation_sample_report)):
        if split_report.get("config_sha256") != config["_config_sha256"]:
            raise ValueError(f"{split_name} sample config hash differs from the current config")
        if split_report.get("code_sha256") != config["_code_sha256"]:
            raise ValueError(f"{split_name} sample code hash differs from the current code")
    source_hashes = train_sample_report["manifest_sha256"]
    if source_hashes != validation_sample_report["manifest_sha256"]:
        raise ValueError("train and validation sample manifests differ")
    config["_source_manifest_sha256"] = source_hashes
    baseline_state, initial_meta = _load_baseline_initial_state(config)
    config["_initial_predictor_sha256"] = initial_meta["sha256"]
    pos_weight = class_positive_weight(train_data["direction_targets"])
    print(json.dumps({
        "event": "training_start", "device": device_name,
        "train_windows": len(train_data["coarse"]),
        "validation_windows": len(validation_data["coarse"]),
        "train_nonzero_direction_targets": int(np.count_nonzero(train_data["direction_targets"])),
        "validation_nonzero_direction_targets": int(np.count_nonzero(validation_data["direction_targets"])),
        "direction_loss_weight": config["direction_loss_weight"],
        "direction_pos_weight": pos_weight,
        "source_manifest_sha256": source_hashes,
        "initial_predictor_sha256": initial_meta["sha256"],
        "tokenizer_sha256": tokenizer_sha256,
    }, sort_keys=True), flush=True)

    reports = []
    for name in ("baseline", "expanded"):
        reports.append(_train_one(
            name, config, baseline_state, train_data, validation_data,
            device=device, device_name=device_name,
            pos_weight_value=pos_weight, resume=resume,
        ))
    _json_dump(_run_root(config) / "training_comparison.json", {
        "status": "complete",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "validation_primary_metric": "last-bar nonzero close-return direction accuracy; best epoch selected on 2025 validation only",
        "samples": {
            "train": train_sample_report,
            "validation": validation_sample_report,
        },
        "tokenizer": tokenizer_meta,
        "initial_predictor": initial_meta,
        "config_sha256": config["_config_sha256"],
        "code_sha256": config["_code_sha256"],
        "source_code_sha256": config["_source_code_sha256"],
        "models": reports,
    })


def _load_model_for_evaluation(
    name: str,
    config: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> CoarseFinePredictor:
    model = _new_predictor(config["models"][name], config)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.eval().to(device)
    return model


def _metrics_from_arrays(
    labels: np.ndarray,
    logits: np.ndarray,
    token_returns: np.ndarray,
    metadata: list[dict[str, Any]],
    train_labels: np.ndarray,
    train_markets: np.ndarray,
    train_timeframes: np.ndarray,
) -> dict[str, Any]:
    valid = labels != 0
    truth_up = labels[valid] > 0
    head_up = logits[valid] >= 0
    token_up = token_returns[valid] > 0
    counts = {
        "nonzero_targets": int(valid.sum()),
        "up_targets": int(np.count_nonzero(truth_up)),
        "down_targets": int(np.count_nonzero(~truth_up)),
    }
    if not valid.any():
        return {"count": counts, "direction_head": None, "decoded_token": None}
    group_majority: dict[tuple[int, int], bool] = {}
    for market_id in np.unique(train_markets):
        for timeframe_id in np.unique(train_timeframes):
            mask = (train_markets == market_id) & (train_timeframes == timeframe_id) & (train_labels != 0)
            if mask.any():
                group_majority[(int(market_id), int(timeframe_id))] = bool(np.count_nonzero(train_labels[mask] > 0) >= np.count_nonzero(train_labels[mask] < 0))
    majority = np.asarray([
        group_majority.get((int(row["market_id"]), int(row["timeframe_id"])), True)
        for row in metadata
    ], dtype=bool)[valid]

    def summary(predicted: np.ndarray) -> dict[str, Any]:
        up = truth_up
        down = ~truth_up
        up_recall = float(np.mean(predicted[up] == up[up])) if up.any() else None
        down_recall = float(np.mean(predicted[down] == up[down])) if down.any() else None
        return {
            "accuracy": float(np.mean(predicted == up)),
            "balanced_accuracy": float((up_recall + down_recall) / 2) if up_recall is not None and down_recall is not None else None,
            "up_recall": up_recall,
            "down_recall": down_recall,
        }

    per_market_timeframe: dict[str, Any] = {}
    for key in sorted({(row["market"], row["timeframe"]) for row in metadata}):
        mask = np.asarray([
            (row["market"], row["timeframe"]) == key for row in metadata
        ], dtype=bool) & valid
        if mask.any():
            sub_truth = labels[mask] > 0
            sub_head = logits[mask] >= 0
            sub_token = token_returns[mask] > 0
            per_market_timeframe["/".join(key)] = {
                "count": int(mask.sum()),
                "direction_head_accuracy": float(np.mean(sub_head == sub_truth)),
                "decoded_token_accuracy": float(np.mean(sub_token == sub_truth)),
                "up_fraction": float(np.mean(sub_truth)),
            }

    per_group: dict[str, Any] = {}
    for key in sorted({(row["market"], row["timeframe"], row["month"]) for row in metadata}):
        mask = np.asarray([
            (row["market"], row["timeframe"], row["month"]) == key for row in metadata
        ], dtype=bool) & valid
        if mask.any():
            sub_truth = labels[mask] > 0
            sub_head = logits[mask] >= 0
            sub_token = token_returns[mask] > 0
            per_group["/".join(key)] = {
                "count": int(mask.sum()),
                "direction_head_accuracy": float(np.mean(sub_head == sub_truth)),
                "decoded_token_accuracy": float(np.mean(sub_token == sub_truth)),
                "up_fraction": float(np.mean(sub_truth)),
            }
    return {
        "count": counts,
        "direction_head": summary(head_up),
        "decoded_token": summary(token_up),
        "training_majority_direction_baseline": summary(majority),
        "random_50_percent_reference": 0.5,
        "up_fraction": float(np.mean(truth_up)),
        "per_market_timeframe": per_market_timeframe,
        "per_market_timeframe_month": per_group,
    }


def evaluate(config: dict[str, Any], *, force: bool = False) -> None:
    root = _run_root(config)
    comparison_path = root / "training_comparison.json"
    if not comparison_path.is_file():
        raise FileNotFoundError("both predictor runs must finish before final 2026 evaluation")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if comparison.get("status") != "complete":
        raise ValueError("predictor comparison is not marked complete")
    if comparison.get("config_sha256") != config["_config_sha256"]:
        raise ValueError("training comparison configuration hash differs from evaluation config")
    if comparison.get("code_sha256") != config["_code_sha256"]:
        raise ValueError("training comparison code hash differs from evaluation code")
    sample_dir = root / "samples" / "test-2026"
    sample_path = sample_dir / "samples.npz"
    ids_path = sample_dir / "sample_ids.jsonl"
    if force or not sample_path.is_file() or not ids_path.is_file():
        arrays, metadata, report = build_balanced_samples(
            Path(config["data_root"]).expanduser(),
            split_name="test-2026",
            lower_utc=config["split"]["test_lower_utc"],
            upper_utc_exclusive=config["split"]["test_upper_utc_exclusive"],
            sample_count=int(config["test_sample_count"]),
            context=int(config["context"]),
            seed=int(config["seed"]) + 202_600,
            oversample=float(config.get("sampling_oversample", 1.7)),
        )
        _save_sample_split(sample_dir, arrays, metadata, report)
    report_path = sample_dir / "sample_report.json"
    test_report = json.loads(report_path.read_text(encoding="utf-8"))
    if test_report["upper_utc_exclusive"] != config["split"]["test_upper_utc_exclusive"]:
        raise ValueError("test sample cutoff differs from frozen evaluation config")
    if test_report.get("config_sha256") != config["_config_sha256"]:
        raise ValueError("test sample configuration hash differs from current evaluation config")
    if test_report.get("code_sha256") != config["_code_sha256"]:
        raise ValueError("test sample preparation code hash differs from current code")

    device, device_name = _device()
    tokenizer, tokenizer_meta = _load_tokenizer(config, device)
    test_tokens_path = root / "tokens" / "test-2026.npz"
    test_data = _tokenize_split(
        split_path=sample_path,
        token_path=test_tokens_path,
        tokenizer=tokenizer,
        device=device,
        batch_size=int(config.get("tokenize_batch_size", 8)),
        tokenizer_sha256=tokenizer_meta["checkpoint_sha256"],
        force=force,
    )
    metadata = [json.loads(line) for line in ids_path.read_text(encoding="utf-8").splitlines() if line]
    sample_arrays = _load_npz(sample_path)
    labels = sample_arrays["direction_targets"][:, -1].astype(np.int8)
    train_arrays = _load_npz(root / "samples" / "train" / "samples.npz")
    train_labels = train_arrays["direction_targets"][:, 1:].reshape(-1)
    train_markets = np.repeat(train_arrays["market_ids"], train_arrays["direction_targets"].shape[1] - 1)
    train_timeframes = np.repeat(train_arrays["timeframe_ids"], train_arrays["direction_targets"].shape[1] - 1)
    mixed_precision = bool(config.get("mixed_precision", True)) and device.type == "cuda"
    results = []

    for name in ("baseline", "expanded"):
        checkpoint_path = root / "models" / name / "checkpoints" / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"missing best checkpoint for {name}: {checkpoint_path}")
        model = _load_model_for_evaluation(name, config, checkpoint_path, device)
        head_logits: list[np.ndarray] = []
        token_returns: list[np.ndarray] = []
        started = time.monotonic()
        with torch.inference_mode():
            for start in range(0, len(test_data["coarse"]), int(config["batch_size"])):
                stop = start + int(config["batch_size"])
                coarse = torch.from_numpy(test_data["coarse"][start:stop].astype(np.int64)).to(device)
                fine = torch.from_numpy(test_data["fine"][start:stop].astype(np.int64)).to(device)
                markets = torch.from_numpy(test_data["market_ids"][start:stop]).to(device)
                timeframes = torch.from_numpy(test_data["timeframe_ids"][start:stop]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed_precision):
                    output = model(coarse, fine, sample_coarse=False, market_ids=markets, timeframe_ids=timeframes)
                    pred_coarse = output["coarse_logits"][:, -1].argmax(dim=-1, keepdim=True)
                    pred_fine = output["fine_logits"][:, -1].argmax(dim=-1, keepdim=True)
                    decoded = tokenizer.decode_codes(pred_coarse, pred_fine)
                head_logits.append(output["direction_logits"][:, -1].detach().float().cpu().numpy())
                token_returns.append((decoded[:, 0, 0] + decoded[:, 0, 3]).detach().float().cpu().numpy())
        model_metrics = _metrics_from_arrays(
            labels,
            np.concatenate(head_logits),
            np.concatenate(token_returns),
            metadata,
            train_labels,
            train_markets,
            train_timeframes,
        )
        model_head_logits = np.concatenate(head_logits)
        model_token_returns = np.concatenate(token_returns)
        prediction_root = root / "predictions_2026"
        prediction_root.mkdir(parents=True, exist_ok=True)
        prediction_path = prediction_root / f"{name}.jsonl"
        with prediction_path.open("w", encoding="utf-8") as handle:
            for row, label, logit, token_return in zip(
                metadata, labels, model_head_logits, model_token_returns, strict=True
            ):
                prediction = {
                    **row,
                    "true_close_to_close_direction": int(label),
                    "direction_logit": float(logit),
                    "direction_head_prediction": 1 if logit >= 0 else -1,
                    "decoded_token_direction": int(np.sign(token_return)),
                    "decoded_close_return_feature_milli": float(token_return),
                }
                handle.write(json.dumps(prediction, ensure_ascii=False, sort_keys=True) + "\n")
        result = {
            "model": name,
            "architecture": config["models"][name],
            "best_epoch": int(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["epoch"]),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "prediction_file": str(prediction_path),
            "inference_seconds": round(time.monotonic() - started, 2),
            "metrics": model_metrics,
        }
        results.append(result)
        del model

    report = {
        "status": "complete",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol": {
            "target": "one-step close-to-close sign; exact-zero returns excluded from direction accuracy",
            "primary_metric": "direction-head accuracy at threshold 0.5, over nonzero returns",
            "secondary_metrics": ["balanced accuracy", "decoded-token direction accuracy", "training majority-direction baseline"],
            "test_period_utc": [config["split"]["test_lower_utc"], config["split"]["test_upper_utc_exclusive"]],
            "sample_count": len(metadata),
            "sampled_by": "active instrument-month, balanced across market and timeframe",
            "model_selection": "2025 validation only; no 2026 test metrics used during training or checkpoint selection",
            "timeframes": [name for name, _ in TIMEFRAMES],
            "markets": [item[0] for item in MARKETS],
            "context": config["context"],
            "coarse_bits": config["coarse_bits"],
            "fine_bits": config["fine_bits"],
            "source_manifest_sha256": test_report["manifest_sha256"],
            "test_sample_sha256": _sha256(sample_path),
            "config_sha256": config["_config_sha256"],
            "code_sha256": config["_code_sha256"],
            "source_code_sha256": config["_source_code_sha256"],
        },
        "device": device_name,
        "tokenizer_sha256": tokenizer_meta["checkpoint_sha256"],
        "models": results,
    }
    report_path = root / "evaluation_2026.json"
    _json_dump(report_path, report)
    lines = [
        "# Shi directional multitimeframe: 2026 holdout",
        "",
        f"Test samples: {len(metadata):,}; period: {report['protocol']['test_period_utc'][0]} to {report['protocol']['test_period_utc'][1]} (exclusive).",
        "Direction is close-to-close sign; exact-zero returns are excluded. Checkpoint selection used 2025 validation only.",
        "",
        "| Predictor | Config | Direction-head accuracy | Balanced accuracy | Decoded-token direction accuracy | Training-majority baseline |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in results:
        metrics = item["metrics"]
        cfg = item["architecture"]
        lines.append(
            f"| {item['model']} | {cfg['layers']} layers × {cfg['width']} × {cfg['heads']} heads | "
            f"{metrics['direction_head']['accuracy']:.4%} | {metrics['direction_head']['balanced_accuracy']:.4%} | "
            f"{metrics['decoded_token']['accuracy']:.4%} | {metrics['training_majority_direction_baseline']['accuracy']:.4%} |"
        )
    (root / "evaluation_2026.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"event": "evaluation_complete", "report": str(report_path), "models": results}, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--config", default=str(Path(__file__).with_name("configs") / "directional_multitimeframe.json"))
    parser.add_argument("--force", action="store_true", help="rebuild sample artifacts")
    parser.add_argument("--resume", action="store_true", help="resume predictor training from Drive checkpoints")
    parser.add_argument("--force-token-cache", action="store_true", help="rebuild tokenizer token caches")
    args = parser.parse_args()
    config = _load_config(Path(args.config))
    if args.command == "prepare":
        prepare(config, force=args.force)
    elif args.command == "train":
        train(config, resume=args.resume, force_token_cache=args.force_token_cache)
    else:
        evaluate(config, force=args.force)


if __name__ == "__main__":
    main()
