# coding: utf-8
"""
模型推理、checkpoint 加载与训练工具函数。
Model inference, checkpoint loading, and training utility functions.

该模块保留上游通用推理流程，并补充了对 Lightning/DataParallel 外层键名前缀的兼容处理。
This module preserves the upstream generic inference flow and adds compatibility
for Lightning/DataParallel outer key prefixes.
"""

__author__ = "Roman Solovyev (ZFTurbo): https://github.com/ZFTurbo/"

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import loralib as lora
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from ml_collections import ConfigDict
from torch.optim import SGD, Adam, AdamW, RAdam, RMSprop
from tqdm.auto import tqdm

from .device import get_autocast_context, resolve_device
from .muon import SingleDeviceMuonWithAuxAdam


def demix(  # noqa: C901
    config: ConfigDict, model: torch.nn.Module, mix: torch.Tensor, device: torch.device, model_type: str, pbar: bool = False
) -> Union[Dict[str, np.ndarray], np.ndarray]:
    """
    General chunked inference path for the registered non-DnR-specialized models.

    Fast profile applies the same safe infrastructure to BS-RoFormer, MDX23C,
    HTDemucs, SCNet, Apollo, Conformer, and other models routed through this
    function: batched CPU-to-XPU transfer, optional budgeted XPU accumulation,
    XPU AMP policy, OOM batch fallback, and stage telemetry. Model chunk and
    overlap geometry remains config-driven; this function never imposes a
    generic hop size on architectures whose boundary protocol differs.
    """
    import time

    should_print = not dist.is_initialized() or dist.get_rank() == 0
    mix = torch.as_tensor(mix, dtype=torch.float32)

    # DnR models with dictionary/overlap-add semantics retain their dedicated engine.
    if model_type in ("bandit_v2", "dbs_tiger", "sfc_locoformer"):
        from .bandit_inference import demix_bandit_v2

        return demix_bandit_v2(config, model, mix, device, pbar=pbar and should_print)

    device = torch.device(device)
    profile_fast = os.environ.get("SURROUND_PERF_PROFILE", "balanced").strip().lower() == "fast"
    xpu_fast = profile_fast and device.type == "xpu"

    mode = "demucs" if model_type == "htdemucs" else "generic"
    if mode == "demucs":
        chunk_size = int(config.training.samplerate * config.training.segment)
        num_instruments = len(config.training.instruments)
        num_overlap = int(config.inference.num_overlap)
        step = chunk_size // num_overlap
    else:
        if "chunk_size" in config.inference:
            chunk_size = int(config.inference.chunk_size)
        else:
            chunk_size = int(config.audio.chunk_size)
        num_instruments = len(prefer_target_instrument(config))
        num_overlap = int(config.inference.num_overlap)
        fade_size = chunk_size // 10
        step = chunk_size // num_overlap
        border = chunk_size - step
        length_init = int(mix.shape[-1])
        windowing_array = _getWindowingArray(chunk_size, fade_size)
        if length_init > 2 * border and border > 0:
            mix = nn.functional.pad(mix, (border, border), mode="reflect")

    if chunk_size <= 0 or step <= 0 or num_instruments <= 0:
        raise ValueError(
            f"Invalid inference geometry for {model_type}: "
            f"chunk_size={chunk_size}, step={step}, stems={num_instruments}"
        )

    configured_batch_size = max(1, int(getattr(config.inference, "batch_size", 1) or 1))
    batch_size = configured_batch_size
    if xpu_fast:
        batch_size = max(1, int(os.environ.get("SURROUND_FAST_BATCH_SIZE", "2")))
    batch_override = os.environ.get("SURROUND_BATCH_SIZE", "").strip()
    if batch_override:
        batch_size = int(batch_override)
    if batch_size <= 0:
        raise ValueError("SURROUND_BATCH_SIZE must be a positive integer")

    inference_started = time.perf_counter()
    use_amp = bool(getattr(config.training, "use_amp", True))
    amp_dtype = torch.float16
    if xpu_fast:
        use_amp = os.environ.get("SURROUND_FAST_XPU_AMP", "1").strip().lower() in ("1", "true", "yes", "on")
        dtype_name = os.environ.get("SURROUND_FAST_XPU_AMP_DTYPE", "float16").strip().lower()
        if dtype_name == "bfloat16":
            amp_dtype = torch.bfloat16
        elif dtype_name != "float16":
            raise ValueError("SURROUND_FAST_XPU_AMP_DTYPE must be float16 or bfloat16")

    # For generic overlap-add the window counter is identical for all stems.
    # A single counter plane is mathematically equivalent and saves substantial memory.
    req_shape = (num_instruments,) + tuple(mix.shape)
    counter_shape = (1,) + tuple(mix.shape)
    accumulator_bytes = (
        int(np.prod(req_shape)) + int(np.prod(counter_shape)) + int(chunk_size)
    ) * 4

    overlap_mode = os.environ.get(
        "SURROUND_XPU_OUTPUT_ACCUMULATOR",
        "auto" if xpu_fast else "off",
    ).strip().lower()
    if overlap_mode not in ("off", "auto", "on", "1", "true"):
        raise ValueError("SURROUND_XPU_OUTPUT_ACCUMULATOR must be off, auto, or on")
    max_accumulator_mb = max(64, int(os.environ.get("SURROUND_XPU_OUTPUT_MAX_MB", "512")))
    use_xpu_accumulator = (
        xpu_fast
        and overlap_mode in ("auto", "on", "1", "true")
        and accumulator_bytes <= max_accumulator_mb * 1024 * 1024
    )
    if xpu_fast and overlap_mode in ("auto", "on", "1", "true") and not use_xpu_accumulator:
        print(
            "[PERF] XPU output accumulator disabled by memory budget: "
            f"{accumulator_bytes / (1024 * 1024):.1f} MiB > {max_accumulator_mb} MiB; "
            "using CPU accumulation."
        )

    accumulation_device = device if use_xpu_accumulator else torch.device("cpu")
    allocation_started = time.perf_counter()
    try:
        result = torch.zeros(req_shape, dtype=torch.float32, device=accumulation_device)
        counter = torch.zeros(counter_shape, dtype=torch.float32, device=accumulation_device)
        if mode == "generic":
            windowing_array = windowing_array.to(accumulation_device)
    except RuntimeError as exc:
        if not use_xpu_accumulator:
            raise
        print(f"[PERF] XPU accumulator allocation failed; falling back to CPU: {exc}")
        try:
            torch.xpu.synchronize(device)
        except Exception:
            pass
        if hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()
        use_xpu_accumulator = False
        accumulation_device = torch.device("cpu")
        result = torch.zeros(req_shape, dtype=torch.float32)
        counter = torch.zeros(counter_shape, dtype=torch.float32)
        if mode == "generic":
            windowing_array = _getWindowingArray(chunk_size, fade_size)
    allocation_seconds = time.perf_counter() - allocation_started

    transfer_seconds = 0.0
    forward_seconds = 0.0
    output_transfer_seconds = 0.0
    overlap_add_seconds = 0.0
    oom_batch_fallbacks = 0

    i = 0
    batch_data = []
    batch_locations = []
    if pbar and should_print:
        progress_bar = tqdm(total=mix.shape[1], desc="Processing audio chunks", leave=False)
    else:
        progress_bar = None

    def _is_xpu_oom(error: RuntimeError) -> bool:
        message = str(error).lower()
        return device.type == "xpu" and any(
            marker in message
            for marker in ("out of memory", "memory allocation", "allocation failed")
        )

    def _run_model(batch_device: torch.Tensor) -> torch.Tensor:
        nonlocal use_amp
        try:
            with get_autocast_context(device, enabled=use_amp, dtype=amp_dtype):
                return model(batch_device)
        except RuntimeError as exc:
            # Different model families expose different XPU AMP operator support.
            # Retry once in FP32 for non-OOM AMP/runtime incompatibilities, then
            # keep FP32 for the remaining chunks in this file.
            if not (xpu_fast and use_amp and not _is_xpu_oom(exc)):
                raise
            print(
                f"[PERF] {model_type} XPU AMP forward failed; retrying this file in FP32: {exc}"
            )
            try:
                torch.xpu.synchronize(device)
            except Exception:
                pass
            use_amp = False
            return model(batch_device)

    def _forward_batch(batch_cpu: torch.Tensor) -> List[torch.Tensor]:
        nonlocal transfer_seconds, forward_seconds
        transfer_started = time.perf_counter()
        batch_device = batch_cpu.to(device)
        transfer_seconds += time.perf_counter() - transfer_started

        forward_started = time.perf_counter()
        output = _run_model(batch_device)
        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"{model_type} inference must return a tensor, got {type(output).__name__}"
            )
        if output.shape[0] != int(batch_cpu.shape[0]):
            raise RuntimeError(
                f"{model_type} returned batch dimension {output.shape[0]}, "
                f"expected {batch_cpu.shape[0]}"
            )
        outputs = [output[index] for index in range(output.shape[0])]
        forward_seconds += time.perf_counter() - forward_started
        return outputs

    def _flush_batch():
        nonlocal batch_size, transfer_seconds, forward_seconds
        nonlocal output_transfer_seconds, overlap_add_seconds, oom_batch_fallbacks
        nonlocal use_xpu_accumulator, result, counter, windowing_array

        if not batch_data:
            return

        batch_cpu = torch.stack(batch_data, dim=0)
        try:
            outputs = _forward_batch(batch_cpu)
        except RuntimeError as exc:
            if not (xpu_fast and _is_xpu_oom(exc)):
                raise

            # If the result buffers themselves occupy XPU memory, evacuate them
            # to CPU before retrying the same model batch. This gives a low-memory
            # fallback even when batch_size has already reached one.
            if use_xpu_accumulator:
                print(
                    "[PERF] XPU model OOM with device accumulation; moving overlap-add "
                    "buffers to CPU and retrying on XPU."
                )
                try:
                    torch.xpu.synchronize(device)
                except Exception:
                    pass
                result = result.cpu()
                counter = counter.cpu()
                if mode == "generic":
                    windowing_array = windowing_array.cpu()
                use_xpu_accumulator = False
                if hasattr(torch.xpu, "empty_cache"):
                    torch.xpu.empty_cache()
                try:
                    outputs = _forward_batch(batch_cpu)
                except RuntimeError as retry_exc:
                    if not (len(batch_data) > 1 and _is_xpu_oom(retry_exc)):
                        raise
                    outputs = None
            elif len(batch_data) > 1:
                outputs = None
            else:
                raise

            if outputs is None:
                oom_batch_fallbacks += 1
                print(
                    f"[PERF] XPU batch_size={len(batch_data)} ran out of memory; "
                    "retrying these chunks one by one and using batch_size=1 afterwards."
                )
                try:
                    torch.xpu.synchronize(device)
                except Exception:
                    pass
                if hasattr(torch.xpu, "empty_cache"):
                    torch.xpu.empty_cache()
                batch_size = 1
                outputs = []
                for cpu_part in batch_data:
                    outputs.extend(_forward_batch(cpu_part.unsqueeze(0)))

        if not use_xpu_accumulator:
            output_transfer_started = time.perf_counter()
            outputs_for_accumulation = torch.stack(
                [item.detach().float() for item in outputs], dim=0
            ).cpu()
            output_transfer_seconds += time.perf_counter() - output_transfer_started
        else:
            outputs_for_accumulation = [item.detach().float() for item in outputs]

        overlap_started = time.perf_counter()
        for j, (start, seg_len) in enumerate(batch_locations):
            if mode == "generic":
                window = windowing_array.clone()
                if start == 0:
                    window[:fade_size] = 1
                if start + step >= mix.shape[1]:
                    window[-fade_size:] = 1
                sample_output = outputs_for_accumulation[j]
                result[..., start : start + seg_len] += (
                    sample_output[..., :seg_len].float()
                    * window[..., :seg_len]
                )
                counter[..., start : start + seg_len] += window[..., :seg_len]
            else:
                sample_output = outputs_for_accumulation[j]
                result[..., start : start + seg_len] += sample_output[..., :seg_len].float()
                counter[..., start : start + seg_len] += 1.0
        overlap_add_seconds += time.perf_counter() - overlap_started

        batch_data.clear()
        batch_locations.clear()

    try:
        with torch.inference_mode():
            while i < mix.shape[1]:
                part = mix[:, i : i + chunk_size]
                chunk_len = int(part.shape[-1])
                if mode == "generic" and chunk_len > chunk_size // 2:
                    pad_mode = "reflect"
                else:
                    pad_mode = "constant"
                part = nn.functional.pad(
                    part,
                    (0, chunk_size - chunk_len),
                    mode=pad_mode,
                    value=0,
                )
                batch_data.append(part)
                batch_locations.append((i, chunk_len))
                i += step

                if len(batch_data) >= batch_size or i >= mix.shape[1]:
                    _flush_batch()

                if progress_bar:
                    progress_bar.update(step)
    finally:
        if progress_bar:
            progress_bar.close()

    # Account for asynchronous device execution without forcing a sync after every batch.
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)

    finalize_started = time.perf_counter()
    estimated_sources = result / counter
    estimated_sources = estimated_sources.detach().float().cpu().numpy()
    np.nan_to_num(estimated_sources, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "generic":
        if length_init > 2 * border and border > 0:
            estimated_sources = estimated_sources[..., border:-border]
    finalize_seconds = time.perf_counter() - finalize_started
    total_seconds = time.perf_counter() - inference_started
    duration_seconds = float(mix.shape[-1] - (2 * border if mode == "generic" and length_init > 2 * border else 0)) / float(
        getattr(getattr(config, "audio", None), "sample_rate", getattr(getattr(config, "training", None), "samplerate", 44100)) or 44100
    )
    realtime_factor = total_seconds / duration_seconds if duration_seconds > 0 else 0.0

    if should_print:
        print(
            "[PERF] "
            f"engine=generic model={model_type} profile={'fast' if xpu_fast else 'balanced'} "
            f"device={device} batch={batch_size} amp={use_amp} amp_dtype={amp_dtype} "
            f"xpu_accumulator={use_xpu_accumulator} accumulator_mib={accumulator_bytes / (1024 * 1024):.1f} "
            f"oom_batch_fallbacks={oom_batch_fallbacks} chunk_s={chunk_size / max(1, int(getattr(config.audio, 'sample_rate', 44100) or 44100)):.2f} "
            f"hop_s={step / max(1, int(getattr(config.audio, 'sample_rate', 44100) or 44100)):.2f} "
            f"allocation_s={allocation_seconds:.3f} input_transfer_s={transfer_seconds:.3f} "
            f"model_forward_s={forward_seconds:.3f} output_transfer_s={output_transfer_seconds:.3f} "
            f"overlap_add_s={overlap_add_seconds:.3f} finalize_s={finalize_seconds:.3f} "
            f"total_s={total_seconds:.3f} realtime_factor={realtime_factor:.3f}x"
        )

    # Return the result as a dictionary or a single array.
    if mode == "demucs":
        instruments = config.training.instruments
    else:
        instruments = prefer_target_instrument(config)
    ret_data = {k: v for k, v in zip(instruments, estimated_sources)}

    if mode == "demucs" and num_instruments <= 1:
        return estimated_sources
    return ret_data

def initialize_model_and_device(
    model: torch.nn.Module, device_ids: List[int]
) -> Tuple[Union[torch.device, str], torch.nn.Module]:
    """
    Move a model to the correct computation device and wrap with DataParallel if needed.

    Selects GPU(s) if CUDA is available; otherwise defaults to CPU. If multiple
    GPU IDs are provided, wraps the model with `nn.DataParallel` for multi-GPU
    execution.

    Args:
        model (torch.nn.Module): PyTorch model to be initialized.
        device_ids (List[int]): List of GPU device IDs to use. If length > 1,
            the model will be wrapped with DataParallel.

    Returns:
        Tuple[Union[torch.device, str], torch.nn.Module]: A tuple containing:
            - The computation device (`torch.device` or "cpu").
            - The model moved to that device (wrapped in DataParallel if applicable).
    """

    # Normalize device IDs because some callers provide an integer
    # while others provide a list.
    if isinstance(device_ids, int):
        selected_device_ids = [device_ids]
    else:
        selected_device_ids = list(device_ids or [])

    device = resolve_device(device_ids=selected_device_ids)

    # PyTorch DataParallel is used here only for CUDA multi-GPU execution.
    # XPU currently runs on one selected Intel device.
    if device.type == "cuda" and len(selected_device_ids) > 1:
        model = nn.DataParallel(
            model,
            device_ids=selected_device_ids,
        )

    elif device.type == "xpu" and len(selected_device_ids) > 1:
        print(
            "Intel XPU inference currently uses one device; "
            f"selected {device}."
        )

    model = model.to(device)

    if device.type == "cpu":
        print("CUDA and XPU are unavailable. Running on CPU.")

    return device, model


def get_optimizer(config: ConfigDict, model: torch.nn.Module) -> torch.optim.Optimizer:  # noqa: C901
    """
    Create and configure an optimizer for training.

    Selects the optimizer type based on `config.training.optimizer` and applies
    the corresponding parameters, including support for advanced optimizers
    such as Muon, Prodigy, and 8-bit AdamW. Handles parameter group separation
    for specialized optimizers (e.g., Muon vs. Adam parameters).

    Args:
        config (ConfigDict): Training configuration containing optimizer type,
            learning rate, and optional optimizer-specific parameters.
        model (torch.nn.Module): Model whose parameters will be optimized.

    Returns:
        torch.optim.Optimizer: Initialized optimizer ready for training.

    Raises:
        ValueError: If required optimizer configuration is missing (e.g., for Muon).
        SystemExit: If an unknown optimizer name is encountered.
    """

    should_print = not dist.is_initialized() or dist.get_rank() == 0
    optim_params = dict()
    if "optimizer" in config:
        optim_params = dict(config["optimizer"])
        if config.training.optimizer != "muon" and should_print:
            print(f"Optimizer params from config:\n{optim_params}")

    name_optimizer = getattr(config.training, "optimizer", "No optimizer in config")

    if name_optimizer == "adam":
        optimizer = Adam(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == "adamw":
        optimizer = AdamW(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == "radam":
        optimizer = RAdam(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == "rmsprop":
        optimizer = RMSprop(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == "prodigy":
        from prodigyopt import Prodigy

        # you can choose weight decay value based on your problem, 0 by default
        # We recommend using lr=1.0 (default) for all networks.
        optimizer = Prodigy(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == "adamw8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=config.training.lr, **optim_params)
    elif name_optimizer == "muon":
        if should_print:
            print("Using Muon optimizer (Single-Device) with AdamW for auxiliary parameters.")

        muon_params = [p for p in model.parameters() if p.ndim >= 2]
        adam_params = [p for p in model.parameters() if p.ndim < 2]

        if not hasattr(config, "optimizer") or "muon_group" not in config.optimizer or "adam_group" not in config.optimizer:
            raise ValueError(
                "For the 'muon' optimizer, the config must have an 'optimizer' section "
                "with 'muon_group' and 'adam_group' dictionaries."
            )

        muon_group_config = dict(config.optimizer.muon_group)
        adam_group_config = dict(config.optimizer.adam_group)

        if should_print:
            print(f"Muon group params: {muon_group_config}")
            print(f"Adam group params: {adam_group_config}")

        param_groups = [
            dict(params=muon_params, use_muon=True, **muon_group_config),
            dict(params=adam_params, use_muon=False, **adam_group_config),
        ]
        optimizer = SingleDeviceMuonWithAuxAdam(param_groups)
    elif name_optimizer == "sgd":
        if should_print:
            print("Use SGD optimizer")
        optimizer = SGD(model.parameters(), lr=config.training.lr, **optim_params)
    else:
        if should_print:
            print(f"Unknown optimizer: {name_optimizer}")
        exit()
    return optimizer


def normalize_batch(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply mean-variance normalization to a pair of tensors.

    Computes the mean and standard deviation from `x` and normalizes both `x`
    and `y` using those statistics. This ensures the two tensors are scaled
    consistently.

    Args:
        x (torch.Tensor): Input tensor used to compute normalization statistics.
        y (torch.Tensor): Input tensor normalized using the same statistics as `x`.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Normalized tensors `(x, y)`.
    """

    mean = x.mean()
    std = x.std()
    if std != 0:
        x = (x - mean) / std
        y = (y - mean) / std
    return x, y


def apply_tta(
    config,
    model: torch.nn.Module,
    mix: torch.Tensor,
    waveforms_orig: Dict[str, torch.Tensor],
    device: torch.device,
    model_type: str,
) -> Dict[str, torch.Tensor]:
    """
    Enhance source separation results using Test-Time Augmentation (TTA).

    Applies augmentations such as channel reversal and polarity inversion to
    the input mixture, reprocesses with the model, and combines the results
    with the original predictions by averaging.

    Args:
        config: Configuration object with model and inference parameters.
        model (torch.nn.Module): Trained source separation model.
        mix (torch.Tensor): Input mixture tensor of shape (channels, time).
        waveforms_orig (Dict[str, torch.Tensor]): Dictionary of separated
            sources before augmentation.
        device (torch.device): Computation device (CPU or CUDA).
        model_type (str): Model type identifier used for demixing.

    Returns:
        Dict[str, torch.Tensor]: Dictionary of separated sources after applying TTA.
    """

    # Create augmentations: channel inversion and polarity inversion
    track_proc_list = [mix[::-1].copy(), -1.0 * mix.copy()]

    # Process each augmented mixture
    for i, augmented_mix in enumerate(track_proc_list):
        waveforms = demix(config, model, augmented_mix, device, model_type=model_type)
        for el in waveforms:
            if i == 0:
                waveforms_orig[el] += waveforms[el][::-1].copy()
            else:
                waveforms_orig[el] -= waveforms[el]

    # Average the results across augmentations
    for el in waveforms_orig:
        waveforms_orig[el] /= len(track_proc_list) + 1

    return waveforms_orig


def _getWindowingArray(window_size: int, fade_size: int) -> torch.Tensor:
    """
    Generate a windowing array with a linear fade-in at the beginning and a fade-out at the end.

    This function creates a window of size `window_size` where the first `fade_size` elements
    linearly increase from 0 to 1 (fade-in) and the last `fade_size` elements linearly decrease
    from 1 to 0 (fade-out). The middle part of the window is filled with ones.

    Parameters:
    ----------
    window_size : int
        The total size of the window.
    fade_size : int
        The size of the fade-in and fade-out regions.

    Returns:
    -------
    torch.Tensor
        A tensor of shape (window_size,) containing the generated windowing array.

    Example:
    -------
    If `window_size=10` and `fade_size=3`, the output will be:
    tensor([0.0000, 0.5000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 0.5000, 0.0000])
    """

    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)

    window = torch.ones(window_size)
    window[-fade_size:] = fadeout
    window[:fade_size] = fadein
    return window


def prefer_target_instrument(config: ConfigDict) -> List[str]:
    """
    Return the list of target instruments based on the configuration.
    If a specific target instrument is specified in the configuration,
    it returns a list with that instrument. Otherwise, it returns the list of instruments.

    Parameters:
    ----------
    config : ConfigDict
        Configuration object containing the list of instruments or the target instrument.

    Returns:
    -------
    List[str]
        A list of target instruments.
    """
    if getattr(config.training, "target_instrument", None):
        return [config.training.target_instrument]
    else:
        return config.training.instruments


def load_not_compatible_weights(model: torch.nn.Module, old_model: dict, verbose: bool = False) -> None:  # noqa: C901
    """
    Load a possibly incompatible state dict into `model` with best-effort matching.

    Accepts either a raw state_dict or a checkpoint dict with weights under "state" or "state_dict".
    For each param/buffer in `model`: if the name exists and shapes match → copy;
    if ndim matches but shapes differ → zero-pad/crop the source to fit the target;
    if the name is missing or ndim differs → skip. Optional logging on rank 0 when `verbose=True`.

    Args:
        model: Target PyTorch module.
        old_model: Source weights (state_dict or checkpoint dict).
        verbose: Print brief load decisions.

    Returns:
        None
    """

    should_print = verbose and (not dist.is_initialized() or dist.get_rank() == 0)

    new_model = model.state_dict()

    if "state" in old_model:
        # Fix for htdemucs weights loading
        old_model = old_model["state"]
    if "state_dict" in old_model:
        # Fix for apollo weights loading
        old_model = old_model["state_dict"]
    if "model_state_dict" in old_model:
        # Fix for full_check_point
        old_model = old_model["model_state_dict"]

    for el in new_model:
        if el in old_model:
            if should_print:
                print(f"Match found for {el}!")
            if new_model[el].shape == old_model[el].shape:
                if should_print:
                    print("Action: Just copy weights!")
                new_model[el] = old_model[el]
            else:
                if len(new_model[el].shape) != len(old_model[el].shape) and should_print:
                    print("Action: Different dimension! Too lazy to write the code... Skip it")
                else:
                    if should_print:
                        print(f"Shape is different: {tuple(new_model[el].shape)} != {tuple(old_model[el].shape)}")
                    ln = len(new_model[el].shape)
                    max_shape = []
                    slices_old = []
                    slices_new = []
                    for i in range(ln):
                        max_shape.append(max(new_model[el].shape[i], old_model[el].shape[i]))
                        slices_old.append(slice(0, old_model[el].shape[i]))
                        slices_new.append(slice(0, new_model[el].shape[i]))
                    # print(max_shape)
                    # print(slices_old, slices_new)
                    slices_old = tuple(slices_old)
                    slices_new = tuple(slices_new)
                    max_matrix = np.zeros(max_shape, dtype=np.float32)
                    for i in range(ln):
                        max_matrix[slices_old] = old_model[el].cpu().numpy()
                    max_matrix = torch.from_numpy(max_matrix)
                    new_model[el] = max_matrix[slices_new]
        else:
            if should_print:
                print(f"Match not found for {el}!")
    model.load_state_dict(new_model)


def load_lora_weights(model: torch.nn.Module, lora_path: str, device: str = "cpu") -> None:
    """
    Load LoRA weights into a model.
    This function updates the given model with LoRA-specific weights from the specified checkpoint file.
    It does not require the checkpoint to match the model's full state dictionary, as only LoRA layers are updated.

    Parameters:
    ----------
    model : Module
        The PyTorch model into which the LoRA weights will be loaded.
    lora_path : str
        Path to the LoRA checkpoint file.
    device : str, optional
        The device to load the weights onto, by default 'cpu'. Common values are 'cpu' or 'cuda'.

    Returns:
    -------
    None
        The model is updated in place.
    """
    lora_state_dict = torch.load(lora_path, map_location=device)
    model.load_state_dict(lora_state_dict, strict=False)


def _unwrap_checkpoint_state_dict(checkpoint):
    """
    从不同 checkpoint 包装格式中提取 state_dict。
    Extract a state_dict from different checkpoint wrapper formats.

    Params：
    - checkpoint: dict | OrderedDict，已反序列化的 checkpoint 或纯 state_dict。
      dict | OrderedDict, deserialized checkpoint or plain state_dict.

    Returns:
    - dict | OrderedDict：提取后的权重字典。
      dict | OrderedDict, extracted weight dictionary.
    """
    state_dict = checkpoint
    for wrapper_key in ("state", "state_dict", "model_state_dict"):
        if isinstance(state_dict, dict) and wrapper_key in state_dict:
            state_dict = state_dict[wrapper_key]
    return state_dict


def _strip_outer_prefix_for_model(model: torch.nn.Module, state_dict):
    """
    按目标模型自动剥离 Lightning/DataParallel 外层前缀。
    Strip Lightning/DataParallel outer prefixes according to the target model.

    例如官方 Bandit v2 Lightning checkpoint 使用 ``model.stft.window``，
    而纯模型需要 ``stft.window``。
    For example, the official Bandit v2 Lightning checkpoint uses
    ``model.stft.window`` while the plain model requires ``stft.window``.

    Params：
    - model: torch.nn.Module，目标模型。
      torch.nn.Module, target model.
    - state_dict: dict，候选权重字典。
      dict, candidate weight dictionary.

    Returns:
    - dict：键名与目标模型匹配度最高的权重字典。
      dict, weight dictionary whose keys best match the target model.
    """
    if not isinstance(state_dict, dict):
        return state_dict

    model_keys = set(model.state_dict().keys())

    def match_score(candidate):
        """统计候选权重能命中目标模型的键数量 / Count keys matching the target model."""
        return len(set(candidate.keys()) & model_keys)

    candidates = [state_dict]
    for prefix in ("model.", "module."):
        if any(key.startswith(prefix) for key in state_dict):
            stripped = {key[len(prefix) :] if key.startswith(prefix) else key: value for key, value in state_dict.items()}
            candidates.append(stripped)

    best_candidate = max(candidates, key=match_score)

    # Lightning 训练 checkpoint 还可能包含 loss_handler、metric_handler 等系统模块状态。
    # 推理只需要目标模型的参数和缓冲区；过滤这些额外键后仍可执行严格的结构校验。
    # Lightning training checkpoints may also contain system-module states such as
    # loss_handler and metric_handler. Inference only needs target-model parameters
    # and buffers, so filter those extra keys while keeping strict structural validation.
    filtered = {key: value for key, value in best_candidate.items() if key in model_keys}
    return filtered if filtered else best_candidate


def load_start_checkpoint(args: argparse.Namespace, model: torch.nn.Module, old_model, type_: str = "train") -> None:
    """
    Load an initial checkpoint into `model`.

    For `type_ == "train"`, performs a tolerant load using `old_model` (a state dict or a
    checkpoint dict) via `load_not_compatible_weights`, allowing partial shape mismatches.
    For other modes, loads a strict state dict from `args.start_check_point`, with special
    handling for HTDemucs/Apollo checkpoints (keys under "state"/"state_dict"). If
    `args.lora_checkpoint` is set, LoRA weights are applied after the base load.

    Args:
        args: Namespace with at least `start_check_point`, `model_type`, and optionally `lora_checkpoint`.
        model: Target PyTorch module to receive weights.
        old_model: Source weights for tolerant loading in train mode (state dict or checkpoint dict).
        type_: Loading strategy; "train" uses tolerant loading, otherwise strict loading from path.

    Returns:
        None
    """
    should_print = not dist.is_initialized() or dist.get_rank() == 0

    if should_print:
        print(f"Start from checkpoint: {args.start_check_point}")
    if type_ in ["train"]:
        if 1:
            load_not_compatible_weights(model, old_model, verbose=False)
        else:
            model.load_state_dict(torch.load(args.start_check_point))
    else:
        device = "cpu"
        if args.model_type in ["htdemucs", "apollo"]:
            state_dict = torch.load(args.start_check_point, map_location=device, weights_only=False)
        else:
            state_dict = old_model

        state_dict = _unwrap_checkpoint_state_dict(state_dict)
        state_dict = _strip_outer_prefix_for_model(model, state_dict)
        model.load_state_dict(state_dict)

    if args.lora_checkpoint:
        if should_print:
            print(f"Loading LoRA weights from: {args.lora_checkpoint}")
        load_lora_weights(model, args.lora_checkpoint)


def bind_lora_to_model(config: Dict[str, Any], model: nn.Module) -> nn.Module:
    """
    Replaces specific layers in the model with LoRA-extended versions.

    Parameters:
    ----------
    config : Dict[str, Any]
        Configuration containing parameters for LoRA. It should include a 'lora' key with parameters for `MergedLinear`.
    model : nn.Module
        The original model in which the layers will be replaced.

    Returns:
    -------
    nn.Module
        The modified model with the replaced layers.
    """

    if "lora" not in config:
        raise ValueError("Configuration must contain the 'lora' key with parameters for LoRA.")

    replaced_layers = 0  # Counter for replaced layers
    should_print = not dist.is_initialized() or dist.get_rank() == 0

    for name, module in model.named_modules():
        hierarchy = name.split(".")
        layer_name = hierarchy[-1]

        # Check if this is the target layer to replace (and layer_name == 'to_qkv')
        if isinstance(module, nn.Linear):
            try:
                # Get the parent module
                parent_module = model
                for submodule_name in hierarchy[:-1]:
                    parent_module = getattr(parent_module, submodule_name)

                # Replace the module with LoRA-enabled layer
                setattr(
                    parent_module,
                    layer_name,
                    lora.MergedLinear(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        bias=module.bias is not None,
                        **config["lora"],
                    ),
                )
                replaced_layers += 1  # Increment the counter

            except Exception as e:
                if should_print:
                    print(f"Error replacing layer {name}: {e}")

    if replaced_layers == 0 and should_print:
        print("Warning: No layers were replaced. Check the model structure and configuration.")
    elif should_print:
        print(f"Number of layers replaced with LoRA: {replaced_layers}")

    return model


def log_model_info(model: torch.nn.Module, results_path):
    """Log comprehensive model information"""
    model_info = {
        "timestamp": datetime.now().isoformat(),
        "model_class": model.__class__.__name__,
        "model_module": model.__class__.__module__,
    }

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_info["parameters"] = {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": total_params - trainable_params,
        "total_millions": round(total_params / 1e6, 2),
        "trainable_millions": round(trainable_params / 1e6, 2),
    }

    # Get model size in memory
    param_size = 0
    buffer_size = 0

    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    model_size_mb = (param_size + buffer_size) / 1024 / 1024

    model_info["memory"] = {
        "parameters_mb": round(param_size / 1024 / 1024, 2),
        "buffers_mb": round(buffer_size / 1024 / 1024, 2),
        "total_mb": round(model_size_mb, 2),
    }

    # Log layer information
    layer_info = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Only leaf modules
            layer_params = sum(p.numel() for p in module.parameters())
            if layer_params > 0:
                layer_info.append(
                    {
                        "name": name,
                        "type": module.__class__.__name__,
                        "parameters": layer_params,
                    }
                )

    model_info["layers"] = layer_info

    if results_path:
        path = os.path.join(results_path, "model_info.json")
        # Save model info
        with open(path, "w") as f:
            json.dump(model_info, f, indent=2)

    # Log summary
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Model: {model_info['model_class']}")
        print(f"Total parameters: {model_info['parameters']['total']:,} ({model_info['parameters']['total_millions']}M)")
        trainable = model_info["parameters"]["trainable"]
        trainable_millions = model_info["parameters"]["trainable_millions"]
        print(f"Trainable parameters: {trainable:,} ({trainable_millions}M)")
        print(f"Model size: {model_info['memory']['total_mb']:.2f} MB")
        print(f"Number of layers: {len(layer_info)}")


def save_weights(
    store_path: str,
    model: nn.Module,
    device_ids: List[int],
    optimizer: torch.optim.Optimizer,
    epoch: int,
    all_time_all_metrics,
    best_metric: float,
    scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None,
    train_lora: bool = False,
) -> None:
    """
    Save a training checkpoint containing model weights, optimizer/scheduler states, and metadata.

    Behavior:
    - In Distributed Data Parallel (DDP), only rank 0 writes the file to avoid conflicts.
    - If `train_lora` is True, saves only LoRA adapter weights (`lora_state_dict`); otherwise saves the full model.
    - Uses `model.module.state_dict()` when the model is wrapped by DDP/DataParallel.
    - Stores `epoch` and `best_metric` alongside optimizer/scheduler states.

    Args:
        store_path: Destination file path for the checkpoint (will be overwritten).
        model: The model whose weights are being saved (may be wrapped by DDP/DataParallel).
        device_ids: List of GPU device IDs used during training (used to detect DP wrapping in non-DDP runs).
        optimizer: Optimizer whose state will be saved.
        epoch: Current training epoch to record in the checkpoint.
        all_time_all_metrics:
        best_metric: Best validation metric achieved so far.
        scheduler: Optional learning rate scheduler; its state is saved if provided.
        train_lora: If True, save only LoRA adapter weights instead of the full model.

    Returns:
        None
    """

    checkpoint: Dict[str, Any] = {
        "epoch": epoch,
        "optimizer_name": optimizer.__class__.__name__,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_metric": best_metric,
        "all_metrics": all_time_all_metrics,
    }

    # Save model weights
    if train_lora:
        checkpoint["model_state_dict"] = lora.lora_state_dict(model)
    else:
        if dist.is_initialized():
            # In DDP, use .module
            checkpoint["model_state_dict"] = model.module.state_dict()
        else:
            checkpoint["model_state_dict"] = model.state_dict() if len(device_ids) <= 1 else model.module.state_dict()

    # Save only on rank 0 (or if not using DDP)
    if not dist.is_initialized() or dist.get_rank() == 0:
        torch.save(checkpoint, store_path)


def save_last_weights(
    args: argparse.Namespace,
    model: nn.Module,
    device_ids: List[int],
    optimizer: torch.optim.Optimizer,
    epoch: int,
    all_time_all_metrics,
    best_metric: float,
    scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None,
) -> None:
    """
    Save the latest training checkpoint for continuation or recovery.

    The checkpoint is always written to:
        {args.results_path}/last_{args.model_type}.ckpt

    This wraps `save_weights` and ensures the latest model/optimizer/scheduler
    states are recorded, along with the current epoch and best metric. In DDP,
    only rank 0 performs the save. Supports both standard and LoRA training.

    Args:
        all_time_all_metrics:
        args: Training arguments. Must define `results_path`, `model_type`,
              and `train_lora`.
        model: Model instance (may be wrapped by DDP/DataParallel).
        device_ids: List of GPU IDs used for training.
        optimizer: Optimizer whose state will be saved.
        epoch: Current training epoch.
        best_metric: Current best validation metric.
        scheduler: Optional learning rate scheduler to save state for.

    Returns:
        None
    """
    store_path = f"{args.results_path}/last_{args.model_type}.ckpt"
    save_weights(
        store_path,
        model,
        device_ids,
        optimizer,
        epoch,
        all_time_all_metrics,
        best_metric,
        scheduler,
        args.train_lora,
    )


def load_inference_checkpoint_file(checkpoint_path: str, model_type: str, config=None) -> dict:
    """
    按模型类型加载并预处理推理 checkpoint 文件。
    Load and preprocess an inference checkpoint file according to the model type.

    处理两类模型相关差异：
    1. ``.safetensors`` 格式（如 DBS-TIGER 官方权重）无法用 ``torch.load`` 读取，
       改用 ``safetensors.torch.load_file``；
    2. SFC-LoCoformer 的 checkpoint 同时包含原始权重（``model.*``）与 EMA 权重
       （``ema_model.module.*``）；当配置启用 ``use_ema_weights`` 时提取 EMA 权重并
       剥离线前缀，缺失 EMA 键时回退到原始权重并打印警告。
    Handles two kinds of model-specific differences:
    1. The ``.safetensors`` format (e.g. official DBS-TIGER weights) cannot be read
       with ``torch.load``, so ``safetensors.torch.load_file`` is used instead;
    2. SFC-LoCoformer checkpoints contain both raw weights (``model.*``) and EMA
       weights (``ema_model.module.*``); when the config enables ``use_ema_weights``,
       the EMA weights are extracted with the offline prefix stripped, falling back
       to the raw weights with a warning when EMA keys are absent.

    Params：
        checkpoint_path (str): checkpoint 文件路径 / Checkpoint file path.
        model_type (str): 模型类型标识 / Model type identifier.
        config: 模型配置对象，可包含 ``training.use_ema_weights`` / Model configuration
            object, optionally containing ``training.use_ema_weights``.

    Returns:
        dict: 反序列化并按需重映射后的权重字典 / Deserialized weight dictionary,
            remapped when necessary.
    """
    if str(checkpoint_path).endswith(".safetensors"):
        # safetensors 是纯权重格式，反序列化本身不存在 pickle 代码执行风险。
        # safetensors is a pure weight format; deserialization carries no pickle
        # code-execution risk.
        from safetensors.torch import load_file

        checkpoint = load_file(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")

    use_ema = bool(getattr(getattr(config, "training", None), "use_ema_weights", False)) if config is not None else False
    if model_type == "sfc_locoformer" and use_ema and isinstance(checkpoint, dict):
        ema_prefix = "ema_model.module."
        # 上游 checkpoint 可能直接是 state_dict，也可能包在 state_dict 键下。
        # The upstream checkpoint may be a plain state dict or wrapped under a state_dict key.
        container = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if isinstance(container, dict) and any(key.startswith(ema_prefix) for key in container):
            ema_state = {}
            for key, value in container.items():
                if not key.startswith(ema_prefix):
                    continue
                stripped = key[len(ema_prefix) :]
                # n_averaged 等 EMA 计数器不是模型权重，跳过。
                # EMA counters such as n_averaged are not model weights; skip them.
                if not isinstance(value, torch.Tensor):
                    continue
                ema_state[stripped] = value
            if ema_state:
                print(f"Using EMA weights for SFC-LoCoformer ({len(ema_state)} tensors).")
                return ema_state
        print("WARNING: use_ema_weights is enabled but no EMA keys were found; falling back to raw weights.")

    return checkpoint
