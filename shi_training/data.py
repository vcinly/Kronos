"""Deterministic, leakage-safe sampling from Shi's Binance Drive datasets."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds


TIMEFRAMES: tuple[tuple[str, int], ...] = (
    ("1m", 1), ("5m", 5), ("10m", 10), ("30m", 30),
    ("1h", 60), ("4h", 240), ("12h", 720), ("24h", 1440),
)
MARKETS: tuple[tuple[str, int, str, str], ...] = (
    ("spot", 0, "Shi-Binance-Spot-1m-archive-v1", "Shi-Binance-Spot-1m-multitimeframe-v1"),
    ("um", 1, "Shi-UM-1m-archive-v3", "Shi-UM-1m-multitimeframe-v1"),
)
COLUMNS = [
    "ts_utc", "open", "high", "low", "close", "volume", "turnover",
    "quality_flags", "is_final",
]


@dataclass(frozen=True)
class InstrumentSource:
    market: str
    market_id: int
    timeframe: str
    timeframe_id: int
    interval_minutes: int
    instrument_id: str
    symbol: str
    path: Path
    has_instrument_id: bool
    first_ts: int
    last_ts: int


@dataclass(frozen=True)
class SampleRequest:
    source: InstrumentSource
    month: str
    month_start: int
    month_end: int
    request_index: int
    seed: int


def _parse_timestamp(value: str | int) -> int:
    if isinstance(value, int):
        return value // 1000 if value > 10_000_000_000 else value
    if value.isdigit():
        number = int(value)
        return number // 1000 if number > 10_000_000_000 else number
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def _read_manifest(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_inventory(data_root: Path) -> tuple[list[InstrumentSource], dict[str, str]]:
    """Load source metadata and map aggregate shards back to their instruments."""
    inventory: list[InstrumentSource] = []
    hashes: dict[str, str] = {}
    timeframe_ids = {name: index for index, (name, _) in enumerate(TIMEFRAMES)}
    selected_timeframes = dict(TIMEFRAMES)

    for market, market_id, archive_name, multi_name in MARKETS:
        archive_root = data_root / archive_name
        archive_manifest, archive_hash = _read_manifest(archive_root / "manifest.json")
        if archive_manifest.get("complete") is not True:
            raise ValueError(f"1m source archive is not complete: {archive_root}")
        hashes[f"{market}:1m"] = archive_hash
        audit_path = archive_root / "audit_report.json"
        audit, audit_hash = _read_manifest(audit_path)
        if audit.get("passed") is not True:
            raise ValueError(f"1m source archive audit did not pass: {audit_path}")
        hashes[f"{market}:1m_audit"] = audit_hash
        archive_files = archive_manifest.get("files")
        if not isinstance(archive_files, dict) or not archive_files:
            raise ValueError(f"1m source manifest has no files: {archive_root}")
        for instrument_id, record in sorted(archive_files.items()):
            inventory.append(InstrumentSource(
                market=market,
                market_id=market_id,
                timeframe="1m",
                timeframe_id=timeframe_ids["1m"],
                interval_minutes=1,
                instrument_id=instrument_id,
                symbol=str(record["symbol"]),
                path=archive_root / record["path"],
                has_instrument_id=False,
                first_ts=_parse_timestamp(record["first_ts_utc"]),
                last_ts=_parse_timestamp(record["last_ts_utc"]),
            ))

        multi_root = data_root / multi_name
        multi_manifest, multi_hash = _read_manifest(multi_root / "manifest.json")
        if multi_manifest.get("status") != "complete":
            raise ValueError(f"multi-timeframe source is not complete: {multi_root}")
        expected_source_hash = multi_manifest.get("source", {}).get("source_manifest_sha256")
        if expected_source_hash != archive_hash:
            raise ValueError(f"aggregate source manifest does not match 1m archive for {market}")
        if multi_manifest.get("source", {}).get("source_audit_passed") is not True:
            raise ValueError(f"multi-timeframe source records a failed 1m audit for {market}")
        hashes[f"{market}:multitimeframe"] = multi_hash
        if int(multi_manifest.get("shards_completed", 0)) <= 0:
            raise ValueError(f"aggregate manifest has no completed shards: {multi_root}")
        shard_size = int(multi_manifest["shard_size_instruments"])
        output_paths = {item["path"] for item in multi_manifest["output_files"]}
        for index, record in enumerate(multi_manifest["per_instrument"]):
            instrument_id = str(record["instrument_id"])
            part = index // shard_size
            for timeframe, interval in TIMEFRAMES[1:]:
                stats = record.get(timeframe, {})
                if int(stats.get("output_rows", 0)) <= 0:
                    continue
                path_relative = f"{timeframe}/part-{part:05d}.parquet"
                if path_relative not in output_paths:
                    raise ValueError(f"aggregate manifest mapping is missing {path_relative}")
                inventory.append(InstrumentSource(
                    market=market,
                    market_id=market_id,
                    timeframe=timeframe,
                    timeframe_id=timeframe_ids[timeframe],
                    interval_minutes=selected_timeframes[timeframe],
                    instrument_id=instrument_id,
                    symbol=str(record["symbol"]),
                    path=multi_root / path_relative,
                    has_instrument_id=True,
                    first_ts=_parse_timestamp(stats["first_ts_utc"]),
                    last_ts=_parse_timestamp(stats["last_ts_utc"]),
                ))
    return inventory, hashes


def _month_bounds(month: str) -> tuple[int, int]:
    start = datetime.strptime(month, "%Y-%m").replace(tzinfo=UTC)
    if start.month == 12:
        end = start.replace(year=start.year + 1, month=1)
    else:
        end = start.replace(month=start.month + 1)
    return int(start.timestamp()), int(end.timestamp())


def _months_between(lower: str, upper: str) -> list[str]:
    start = datetime.fromisoformat(lower.replace("Z", "+00:00")).astimezone(UTC)
    stop = datetime.fromisoformat(upper.replace("Z", "+00:00")).astimezone(UTC)
    cursor = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    months = []
    while cursor < stop:
        months.append(cursor.strftime("%Y-%m"))
        if cursor.month == 12:
            cursor = cursor.replace(year=cursor.year + 1, month=1)
        else:
            cursor = cursor.replace(month=cursor.month + 1)
    return months


def _eligible_for_month(source: InstrumentSource, month_start: int, month_end: int, context: int) -> bool:
    step = source.interval_minutes * 60
    earliest_target = max(month_start, source.first_ts + (context - 1) * step)
    latest_target = min(month_end - step, source.last_ts)
    return earliest_target <= latest_target


def _balanced_requests(
    inventory: list[InstrumentSource],
    *,
    lower_utc: str,
    upper_utc: str,
    sample_count: int,
    context: int,
    seed: int,
    oversample: float = 1.7,
) -> tuple[list[SampleRequest], dict[str, dict[str, int]]]:
    combinations = [(market, timeframe) for market, _, _, _ in MARKETS for timeframe, _ in TIMEFRAMES]
    base, remainder = divmod(sample_count, len(combinations))
    if base < 1:
        raise ValueError("sample_count must provide at least one window per market/timeframe")
    months = _months_between(lower_utc, upper_utc)
    split_lower = _parse_timestamp(lower_utc)
    split_upper = _parse_timestamp(upper_utc)
    requests: list[SampleRequest] = []
    quotas: dict[str, dict[str, int]] = {}
    combo_records: dict[tuple[str, str], list[InstrumentSource]] = {}
    for source in inventory:
        combo_records.setdefault((source.market, source.timeframe), []).append(source)

    for combo_index, (market, timeframe) in enumerate(combinations):
        target_count = base + int(combo_index < remainder)
        records = combo_records.get((market, timeframe), [])
        active_by_month: dict[str, list[InstrumentSource]] = {}
        for month in months:
            month_start, month_end = _month_bounds(month)
            target_start = max(month_start, split_lower)
            target_end = min(month_end, split_upper)
            if target_start >= target_end:
                continue
            active = [row for row in records if _eligible_for_month(row, target_start, target_end, context)]
            if active:
                active_by_month[month] = active
        available_months = sorted(active_by_month)
        if not available_months:
            raise ValueError(f"no eligible windows for {market}/{timeframe} in requested split")
        month_base, month_extra = divmod(target_count, len(available_months))
        combo_name = f"{market}:{timeframe}"
        quotas[combo_name] = {}
        for month_index, month in enumerate(available_months):
            quota = month_base + int(month_index < month_extra)
            quotas[combo_name][month] = quota
            if quota <= 0:
                continue
            rng = np.random.default_rng(seed + combo_index * 1_000_003 + month_index * 97_409)
            active = active_by_month[month]
            active_order = rng.permutation(len(active)).tolist()
            desired_candidates = max(quota + 8, int(math.ceil(quota * oversample)))
            month_start, month_end = _month_bounds(month)
            month_start = max(month_start, split_lower)
            month_end = min(month_end, split_upper)
            for candidate_index in range(desired_candidates):
                if candidate_index < len(active_order):
                    source = active[active_order[candidate_index]]
                else:
                    source = active[int(rng.integers(0, len(active)))]
                request_seed = seed + combo_index * 10_000_019 + month_index * 100_003 + candidate_index
                requests.append(SampleRequest(
                    source=source,
                    month=month,
                    month_start=month_start,
                    month_end=month_end,
                    request_index=candidate_index,
                    seed=request_seed,
                ))
    return requests, quotas


def _dataset_filter(
    dataset: ds.Dataset,
    requests: list[SampleRequest],
    context: int,
) -> ds.Expression:
    timestamp_type = dataset.schema.field("ts_utc").type
    time_field = ds.field("ts_utc")
    expression: ds.Expression | None = None
    for request in requests:
        source = request.source
        step = source.interval_minutes * 60
        activity_lookback = max(1, round(1440 / source.interval_minutes))
        lower = request.month_start - (context + activity_lookback + 2) * step
        upper = request.month_end
        lower_value = pa.scalar(datetime.fromtimestamp(lower, UTC), type=timestamp_type)
        upper_value = pa.scalar(datetime.fromtimestamp(upper, UTC), type=timestamp_type)
        item = (time_field >= lower_value) & (time_field < upper_value)
        if source.has_instrument_id:
            item = item & (ds.field("instrument_id") == source.instrument_id)
        expression = item if expression is None else expression | item
    if expression is None:
        raise ValueError("cannot build a parquet filter with no sample requests")
    return expression


def _features_from_table(
    table: pa.Table,
    *,
    interval_seconds: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if table.num_rows == 0:
        return (
            np.empty((0, 6), np.float32), np.empty(0, np.int64),
            np.empty(0, bool), np.empty(0, np.int8),
        )
    table = table.sort_by([("ts_utc", "ascending")])
    timestamp_array = table["ts_utc"].combine_chunks().to_numpy(zero_copy_only=False)
    timestamps = timestamp_array.astype("datetime64[s]").astype(np.int64)

    def values(name: str, dtype: Any = np.float64) -> np.ndarray:
        return np.asarray(table[name].combine_chunks().to_numpy(zero_copy_only=False), dtype=dtype)

    opening, high, low, close = (values(name) for name in ("open", "high", "low", "close"))
    volume, turnover = values("volume"), values("turnover")
    flags, final = values("quality_flags"), values("is_final")
    finite = np.isfinite(opening) & np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
    positive = finite & (opening > 0) & (high > 0) & (low > 0) & (close > 0)
    activity_ok = np.isfinite(volume) & np.isfinite(turnover) & (volume >= 0) & (turnover >= 0)
    valid = (
        positive & activity_ok & (flags == 0) & (final == 1)
        & (high >= np.maximum(opening, close)) & (low <= np.minimum(opening, close))
    )
    contiguous = np.r_[False, np.diff(timestamps) == interval_seconds]
    previous_valid = np.r_[False, valid[:-1]]
    can_compare = contiguous & previous_valid & positive
    safe_open = np.where(positive, opening, 1.0)
    previous_close = np.r_[safe_open[:1], close[:-1]]
    safe_previous = np.where(can_compare, previous_close, safe_open)
    safe_close = np.where(positive, close, safe_open)
    close_to_close_return = np.where(can_compare, np.log(safe_close / safe_previous), 0.0)
    price = np.column_stack((
        np.where(can_compare, np.log(safe_open / safe_previous) * 1000.0, 0.0),
        np.log(np.maximum(high, 1e-30) / safe_open) * 1000.0,
        np.log(np.maximum(low, 1e-30) / safe_open) * 1000.0,
        np.log(np.maximum(close, 1e-30) / safe_open) * 1000.0,
    ))

    step_minutes = interval_seconds // 60
    lookback = max(1, round(1440 / step_minutes))
    indices = np.arange(len(timestamps), dtype=np.int64)
    starts = np.maximum.accumulate(np.where(np.r_[True, np.diff(timestamps) != interval_seconds], indices, 0))
    left = np.maximum(starts, indices - lookback)

    def rolling_z(raw_values: np.ndarray) -> np.ndarray:
        logged = np.log1p(np.maximum(raw_values, 0.0))
        included = valid & np.isfinite(logged)
        safe = np.where(included, logged, 0.0)
        count_prefix = np.r_[0, np.cumsum(included, dtype=np.int64)]
        sum_prefix = np.r_[0.0, np.cumsum(safe, dtype=np.float64)]
        sq_prefix = np.r_[0.0, np.cumsum(safe * safe, dtype=np.float64)]
        count = count_prefix[indices] - count_prefix[left]
        total = sum_prefix[indices] - sum_prefix[left]
        total_sq = sq_prefix[indices] - sq_prefix[left]
        mean = np.divide(total, count, out=np.zeros(len(indices)), where=count > 0)
        second = np.divide(total_sq, count, out=np.zeros(len(indices)), where=count > 0)
        standard = np.sqrt(np.maximum(second - mean * mean, 1e-4))
        result = np.divide(logged - mean, standard)
        result[count == 0] = 0.0
        return np.clip(result, -8.0, 8.0)

    features = np.column_stack((price, rolling_z(volume), rolling_z(turnover))).astype(np.float32)
    valid &= np.isfinite(features).all(axis=1)
    features = np.clip(np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), -12.0, 12.0)
    direction_targets = np.where(valid & can_compare, np.sign(close_to_close_return), 0).astype(np.int8)
    return features, timestamps, valid, direction_targets


def _candidate_starts(
    valid: np.ndarray,
    timestamps: np.ndarray,
    *,
    month_start: int,
    month_end: int,
    context: int,
    interval_seconds: int,
) -> list[tuple[int, int]]:
    if not len(valid):
        return []
    connected = valid[1:] & valid[:-1] & (np.diff(timestamps) == interval_seconds)
    starts = np.flatnonzero(valid & np.r_[True, ~connected])
    ends = np.flatnonzero(valid & np.r_[~connected, True]) + 1
    left_target = int(np.searchsorted(timestamps, month_start, side="left"))
    right_target = int(np.searchsorted(timestamps, month_end, side="left"))
    ranges = []
    for segment_start, segment_end in zip(starts, ends, strict=True):
        first = max(int(segment_start), left_target - context + 1)
        last = min(int(segment_end) - context, right_target - context)
        if last >= first:
            ranges.append((first, last))
    return ranges


def _select_window(
    features: np.ndarray,
    timestamps: np.ndarray,
    valid: np.ndarray,
    direction_targets: np.ndarray,
    request: SampleRequest,
    context: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    source = request.source
    interval_seconds = source.interval_minutes * 60
    ranges = _candidate_starts(
        valid, timestamps, month_start=request.month_start, month_end=request.month_end,
        context=context, interval_seconds=interval_seconds,
    )
    if not ranges:
        return None
    lengths = np.asarray([last - first + 1 for first, last in ranges], dtype=np.int64)
    total = int(lengths.sum())
    rng = np.random.default_rng(request.seed)
    draw = int(rng.integers(0, total))
    range_index = int(np.searchsorted(np.cumsum(lengths), draw, side="right"))
    prior = int(lengths[:range_index].sum())
    start = ranges[range_index][0] + draw - prior
    window = features[start : start + context]
    target_directions = direction_targets[start : start + context]
    target_ts = int(timestamps[start + context - 1])
    request_id = f"{source.market}:{source.timeframe}:{source.instrument_id}:{request.month}:{target_ts}"
    sample_id = hashlib.sha256(request_id.encode()).hexdigest()[:24]
    return window, target_directions, {
        "sample_id": sample_id,
        "market": source.market,
        "market_id": source.market_id,
        "timeframe": source.timeframe,
        "timeframe_id": source.timeframe_id,
        "instrument_id": source.instrument_id,
        "symbol": source.symbol,
        "month": request.month,
        "target_ts_utc": datetime.fromtimestamp(target_ts, UTC).isoformat().replace("+00:00", "Z"),
    }


def build_balanced_samples(
    data_root: Path,
    *,
    split_name: str,
    lower_utc: str,
    upper_utc_exclusive: str,
    sample_count: int,
    context: int = 512,
    seed: int = 20261227,
    oversample: float = 1.7,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    inventory, manifest_hashes = load_inventory(data_root)
    requests, quotas = _balanced_requests(
        inventory, lower_utc=lower_utc, upper_utc=upper_utc_exclusive,
        sample_count=sample_count, context=context, seed=seed, oversample=oversample,
    )
    grouped: dict[Path, list[SampleRequest]] = {}
    for request in requests:
        grouped.setdefault(request.source.path, []).append(request)

    accepted: dict[str, list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]] = {}
    ordered_groups = sorted(grouped.items(), key=lambda pair: str(pair[0]))
    print(json.dumps({
        "event": "sample_scan_start",
        "split": split_name,
        "source_files": len(ordered_groups),
        "candidate_requests": len(requests),
    }, sort_keys=True), flush=True)
    for group_number, (path, file_requests) in enumerate(ordered_groups, start=1):
        if not path.is_file():
            raise FileNotFoundError(f"missing parquet source: {path}")
        dataset = ds.dataset(str(path), format="parquet")
        filter_expr = _dataset_filter(dataset, file_requests, context)
        table = dataset.to_table(columns=COLUMNS + (["instrument_id"] if "instrument_id" in dataset.schema.names else []), filter=filter_expr)
        if table.num_rows == 0:
            continue
        if "instrument_id" in table.column_names:
            ids = pc.unique(table["instrument_id"]).to_pylist()
            by_id = {str(item): table.filter(pc.equal(table["instrument_id"], item)) for item in ids}
        else:
            by_id = {file_requests[0].source.instrument_id: table}
        feature_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for request in file_requests:
            bars = by_id.get(request.source.instrument_id)
            if bars is None or bars.num_rows == 0:
                continue
            cached = feature_cache.get(request.source.instrument_id)
            if cached is None:
                cached = _features_from_table(
                    bars, interval_seconds=request.source.interval_minutes * 60
                )
                feature_cache[request.source.instrument_id] = cached
            features, timestamps, valid, direction_targets = cached
            selected = _select_window(features, timestamps, valid, direction_targets, request, context)
            if selected is not None:
                name = f"{request.source.market}:{request.source.timeframe}:{request.month}"
                accepted.setdefault(name, []).append(selected)
        if group_number == 1 or group_number % 50 == 0 or group_number == len(ordered_groups):
            print(json.dumps({
                "event": "sample_scan_progress",
                "split": split_name,
                "source_files_done": group_number,
                "source_files_total": len(ordered_groups),
                "accepted_candidates": sum(len(items) for items in accepted.values()),
            }, sort_keys=True), flush=True)

    selected_samples: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    quota_by_name = {
        f"{market}:{timeframe}:{month}": quota
        for market_timeframe, months in quotas.items()
        for market, timeframe in [market_timeframe.split(":", 1)]
        for month, quota in months.items()
    }
    rng = np.random.default_rng(seed + 808_017)
    for name, quota in quota_by_name.items():
        items = list({item[2]["sample_id"]: item for item in accepted.get(name, [])}.values())
        if len(items) > quota:
            order = rng.permutation(len(items))[:quota]
            items = [items[int(index)] for index in order]
        selected_samples.extend(items)

    expected_count = sum(quota_by_name.values())
    if len(selected_samples) != expected_count:
        short = {name: quota - len(accepted.get(name, [])) for name, quota in quota_by_name.items() if len(accepted.get(name, [])) < quota}
        raise RuntimeError(
            f"stratified sampler produced {len(selected_samples)}/{expected_count} valid windows; "
            f"underfilled strata={len(short)}; first={list(short.items())[:12]}"
        )

    selected_samples.sort(key=lambda item: item[2]["sample_id"])
    windows = np.stack([item[0] for item in selected_samples]).astype(np.float32)
    directions = np.stack([item[1] for item in selected_samples]).astype(np.int8)
    metadata = [item[2] for item in selected_samples]
    arrays = {
        "windows": windows,
        "market_ids": np.asarray([item["market_id"] for item in metadata], dtype=np.int64),
        "timeframe_ids": np.asarray([item["timeframe_id"] for item in metadata], dtype=np.int64),
        "direction_targets": directions,
    }
    report = {
        "split": split_name,
        "lower_utc": lower_utc,
        "upper_utc_exclusive": upper_utc_exclusive,
        "requested_windows": sample_count,
        "actual_windows": len(metadata),
        "context": context,
        "seed": seed,
        "manifest_sha256": manifest_hashes,
        "accepted_candidate_counts_by_market_timeframe_month": {
            name: len(accepted.get(name, [])) for name in sorted(quota_by_name)
        },
        "quota_by_market_timeframe_month": quota_by_name,
    }
    return arrays, metadata, report


def class_positive_weight(direction_targets: np.ndarray) -> float:
    labels = np.asarray(direction_targets)
    if labels.ndim == 2 and labels.shape[1] > 0:
        labels = labels[:, 1:]
    valid = labels != 0
    positive = int(np.count_nonzero(labels[valid] > 0))
    negative = int(np.count_nonzero(labels[valid] < 0))
    if positive == 0 or negative == 0:
        raise ValueError("direction labels must contain both up and down targets")
    return float(np.clip(negative / positive, 0.5, 2.0))
