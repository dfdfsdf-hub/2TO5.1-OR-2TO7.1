# -*- coding: utf-8 -*-
"""
Bandit v2 专用分块重叠推理工具。
Bandit v2-specific chunked overlap-add inference utilities.

该模块按上游 Bandit v2 推荐方式使用 8 秒窗口、1 秒 hop 和 Hann 窗加权重叠相加，
同时跳过完全落在裁剪区外的帧，以避免上游参考实现中的无效计算。
This module follows the upstream Bandit v2 recommendation of 8-second windows,
1-second hops, and Hann-weighted overlap-add, while skipping frames completely
outside the cropped region to avoid wasted computation in the reference implementation.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import warnings

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .device import get_autocast_context

# separator/inference.py adds the separator directory to sys.path and imports
# this module as "utils.bandit_inference". In that mode, "..models" would climb
# above the top-level package. Keep compatibility with package-style imports too.
if __package__ == "utils":
    from models.bandit_v2.xpu_gru import (
        xpu_gru_precompute_backend_available,
        xpu_gru_precompute_context,
    )
else:
    from ..models.bandit_v2.xpu_gru import (
        xpu_gru_precompute_backend_available,
        xpu_gru_precompute_context,
    )


@dataclass(frozen=True)
class BanditInferencePlan:
    """
    Bandit v2 分块推理的几何参数计划。
    Geometry plan for Bandit v2 chunked inference.

    Attributes:
        chunk_size (int): 单个模型窗口的采样点数 / Number of samples in one model window.
        hop_size (int): 相邻窗口起点间隔的采样点数 / Hop samples between adjacent window starts.
        front_pad (int): 原始音频前方的填充采样点数 / Padding samples before the original audio.
        right_pad (int): 原始音频后方的填充采样点数 / Padding samples after the original audio.
        end_pad (int): 上游对齐公式中的尾部填充量 / Tail padding in the upstream alignment formula.
        padded_samples (int): 填充后的总采样点数 / Total samples after padding.
    """

    chunk_size: int
    hop_size: int
    front_pad: int
    right_pad: int
    end_pad: int
    padded_samples: int


def _inference_geometry(config: Any, device: Any = None) -> Tuple[int, int, int]:
    """
    读取并校验 Bandit v2 的窗口、hop 与批大小参数。
    Read and validate the Bandit v2 window, hop, and batch-size parameters.

    Params：
        config (Any): 包含 ``audio`` 与 ``inference`` 段的配置对象 / Configuration object
            containing ``audio`` and ``inference`` sections.

    Returns:
        Tuple[int, int, int]: ``(chunk_size, hop_size, batch_size)``。
    """
    chunk_size = int(getattr(config.inference, "chunk_size", getattr(config.audio, "chunk_size", 0)) or 0)
    hop_size = int(getattr(config.inference, "hop_size", 0) or 0)

    if hop_size <= 0:
        num_overlap = max(1, int(getattr(config.inference, "num_overlap", 8) or 8))
        hop_size = chunk_size // num_overlap
    device_obj = torch.device(device) if device is not None else None
    model_class = str(getattr(config, "cls", ""))
    fast_profile = (
        os.environ.get("SURROUND_PERF_PROFILE", "balanced").strip().lower() == "fast"
        and device_obj is not None
        and device_obj.type == "xpu"
        and model_class in ("Bandit", "DBSTIGERAdapter", "SFCLocoformerAdapter")
    )
    if fast_profile and model_class in ("Bandit", "DBSTIGERAdapter"):
        sample_rate = int(getattr(config.audio, "sample_rate", 48000) or 48000)
        fast_hop_seconds = float(os.environ.get("SURROUND_FAST_HOP_SECONDS", "4.0"))
        if fast_hop_seconds <= 0:
            raise ValueError("SURROUND_FAST_HOP_SECONDS must be greater than zero")
        hop_size = int(round(fast_hop_seconds * sample_rate))

    # Explicit per-run override takes precedence over the profile default.
    hop_seconds_override = os.environ.get("SURROUND_BANDIT_HOP_SECONDS", "").strip()
    if hop_seconds_override:
        seconds = float(hop_seconds_override)
        if seconds <= 0:
            raise ValueError("SURROUND_BANDIT_HOP_SECONDS must be greater than zero")
        sample_rate = int(getattr(config.audio, "sample_rate", 48000) or 48000)
        hop_size = int(round(seconds * sample_rate))

    batch_size = max(1, int(getattr(config.inference, "batch_size", 1) or 1))
    if fast_profile:
        default_fast_batch = "1" if model_class == "SFCLocoformerAdapter" else "2"
        batch_size = max(1, int(os.environ.get("SURROUND_FAST_BATCH_SIZE", default_fast_batch)))
    batch_override = os.environ.get("SURROUND_BATCH_SIZE", "").strip()
    if batch_override:
        batch_size = int(batch_override)
    if batch_size <= 0:
        raise ValueError("SURROUND_BATCH_SIZE must be a positive integer")

    if chunk_size <= 0:
        raise ValueError("Bandit v2 chunk_size must be a positive integer")
    if hop_size <= 0 or hop_size > chunk_size:
        raise ValueError("Bandit v2 hop_size must be in the range [1, chunk_size]")

    return chunk_size, hop_size, batch_size


def _build_inference_plan(n_samples: int, chunk_size: int, hop_size: int) -> BanditInferencePlan:
    """
    按上游公式计算反射/常数填充布局。
    Calculate the reflect/constant padding layout with the upstream formula.

    Params：
        n_samples (int): 原始音频采样点数 / Number of original audio samples.
        chunk_size (int): 模型窗口采样点数 / Model window size in samples.
        hop_size (int): 窗口 hop 采样点数 / Window hop size in samples.

    Returns:
        BanditInferencePlan: 分块推理几何计划 / Chunked-inference geometry plan.
    """
    overlap = chunk_size - hop_size
    front_pad = 2 * overlap

    # 上游使用前瞻/后顾各 2 倍重叠区，保证裁剪区处于 Hann 重叠和的稳态。
    # Upstream uses 2x overlap before and after the signal so the cropped region
    # lies in the steady state of the Hann overlap sum.
    n_chunks = int(math.ceil((n_samples + 2 * front_pad - chunk_size) / hop_size)) + 1
    end_pad = (n_chunks - 1) * hop_size + chunk_size - n_samples
    right_pad = front_pad + end_pad
    padded_samples = n_samples + front_pad + right_pad

    return BanditInferencePlan(
        chunk_size=chunk_size,
        hop_size=hop_size,
        front_pad=front_pad,
        right_pad=right_pad,
        end_pad=end_pad,
        padded_samples=padded_samples,
    )


def _pad_with_reflect_fallback(wave: torch.Tensor, left_pad: int, right_pad: int) -> torch.Tensor:
    """
    使用反射填充音频；音频过短时用零补足无法满足反射约束的部分。
    Reflect-pad audio, using zeros for portions that cannot satisfy reflect constraints
    when the input is too short.

    Params：
        wave (torch.Tensor): 形状为 ``(channels, time)`` 的输入波形 / Input waveform
            with shape ``(channels, time)``.
        left_pad (int): 左侧填充采样点数 / Number of samples to pad on the left.
        right_pad (int): 右侧填充采样点数 / Number of samples to pad on the right.

    Returns:
        torch.Tensor: 填充后的波形 / Padded waveform.
    """
    n_samples = int(wave.shape[-1])
    if left_pad == 0 and right_pad == 0:
        return wave
    if n_samples <= 1:
        return F.pad(wave, (left_pad, right_pad), mode="constant")

    # PyTorch 反射填充要求每侧填充量小于输入长度，因此先尽量反射，再用零补齐。
    # PyTorch reflect padding requires each side to be smaller than the input length,
    # so reflect as much as possible first and then use zeros for the remainder.
    max_reflect = n_samples - 1
    reflect_left = min(left_pad, max_reflect)
    reflect_right = min(right_pad, max_reflect)
    padded = F.pad(wave, (reflect_left, reflect_right), mode="reflect")

    remaining_left = left_pad - reflect_left
    remaining_right = right_pad - reflect_right
    if remaining_left > 0 or remaining_right > 0:
        padded = F.pad(padded, (remaining_left, remaining_right), mode="constant")

    return padded


def _first_last_relevant_frames(plan: BanditInferencePlan, n_samples: int, total_frames: int) -> Tuple[int, int]:
    """
    计算与最终裁剪区存在非零重叠的首尾帧索引。
    Calculate the first and last frame indices that have non-zero overlap with the final crop.

    Params：
        plan (BanditInferencePlan): 推理几何计划 / Inference geometry plan.
        n_samples (int): 原始音频采样点数 / Number of original audio samples.
        total_frames (int): 填充波形中的总帧数 / Total frames available in the padded waveform.

    Returns:
        Tuple[int, int]: 闭区间首尾帧索引 / Inclusive first and last frame indices.
    """
    crop_start = plan.front_pad
    crop_end = crop_start + n_samples

    # 帧区间 [start, start+chunk) 只有与 [crop_start, crop_end) 相交时才影响输出。
    # A frame interval [start, start+chunk) affects the output only when it intersects
    # [crop_start, crop_end).
    first_frame = max(0, int(math.ceil((crop_start - plan.chunk_size + 1) / plan.hop_size)))
    last_frame = min(total_frames - 1, int(math.floor((crop_end - 1) / plan.hop_size)))

    if first_frame > last_frame:
        raise RuntimeError("Bandit v2 inference framing produced no overlapping chunks")
    return first_frame, last_frame


def _prepare_mix_tensor(mix: Any) -> torch.Tensor:
    """
    将输入转换为二维浮点波形张量并校验形状。
    Convert input to a two-dimensional floating-point waveform tensor and validate its shape.

    Params：
        mix (Any): NumPy 数组或张量音频 / NumPy array or tensor audio.

    Returns:
        torch.Tensor: 形状为 ``(channels, time)`` 的张量 / Tensor with shape ``(channels, time)``.
    """
    mix_tensor = torch.as_tensor(mix, dtype=torch.float32)
    if mix_tensor.ndim == 1:
        mix_tensor = mix_tensor.unsqueeze(0)
    if mix_tensor.ndim != 2:
        raise ValueError("Bandit v2 input must have shape (channels, time)")
    if int(mix_tensor.shape[-1]) <= 0:
        raise ValueError("Bandit v2 input must not be empty")
    return mix_tensor


def _resolve_stems(config: Any, model: torch.nn.Module) -> list:
    """
    按模型优先、配置兜底的顺序解析 stem 列表。
    Resolve the stem list with model metadata first and configuration as fallback.

    Params：
        config (Any): Bandit v2 配置对象 / Bandit v2 configuration object.
        model (torch.nn.Module): Bandit v2 模型 / Bandit v2 model.

    Returns:
        list: 非空 stem 名称列表 / Non-empty stem-name list.
    """
    configured_stems = list(getattr(config.training, "instruments", []) or [])
    model_stems = list(getattr(model, "stems", []) or [])
    stems = model_stems or configured_stems
    if not stems:
        raise ValueError("Bandit v2 requires at least one configured stem")
    return stems


def _validate_model_output(output: torch.Tensor, expected_shape: Tuple[int, int, int, int]) -> None:
    """
    校验模型输出类型和四维形状。
    Validate the model output type and four-dimensional shape.

    Params：
        output (torch.Tensor): 模型输出 / Model output.
        expected_shape (Tuple[int, int, int, int]): 期望的 ``(batch, stems, channels, time)`` /
            Expected ``(batch, stems, channels, time)``.

    Returns:
        None
    """
    if not isinstance(output, torch.Tensor):
        raise TypeError("Bandit v2 tensor inference must return a tensor")
    if tuple(output.shape) != expected_shape:
        raise RuntimeError(f"Unexpected Bandit v2 output shape: {tuple(output.shape)}, expected {expected_shape}")


def _crop_and_package_results(
    result: torch.Tensor,
    window_sum: torch.Tensor,
    plan: BanditInferencePlan,
    n_samples: int,
    stems: list,
) -> Dict[str, np.ndarray]:
    """
    裁剪重叠相加缓冲区、按窗函数和归一化并打包为 stem 字典。
    Crop the overlap-add buffer, normalize by the window sum, and package a stem dictionary.

    Params：
        result (torch.Tensor): 重叠相加累加缓冲区 / Overlap-add accumulation buffer.
        window_sum (torch.Tensor): 窗函数重叠和 / Overlap sum of the analysis window.
        plan (BanditInferencePlan): 推理几何计划 / Inference geometry plan.
        n_samples (int): 原始音频采样点数 / Number of original audio samples.
        stems (list): stem 名称列表 / Stem-name list.

    Returns:
        Dict[str, np.ndarray]: stem 名称到波形的映射 / Mapping from stem names to waveforms.
    """
    crop_start = plan.front_pad
    crop_end = crop_start + n_samples
    crop_window_sum = window_sum[crop_start:crop_end]
    if bool(torch.any(crop_window_sum <= 0)):
        raise RuntimeError("Bandit v2 overlap-add window sum is zero inside the output crop")

    estimates = result[..., crop_start:crop_end] / crop_window_sum.clamp_min(torch.finfo(torch.float32).eps)
    # Transfer the complete cropped tensor once instead of synchronizing once per stem.
    estimates_numpy = estimates.detach().cpu().numpy()
    separated = {stem: estimates_numpy[index] for index, stem in enumerate(stems)}
    for stem_audio in separated.values():
        np.nan_to_num(stem_audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return separated


def demix_bandit_v2(
    config: Any,
    model: torch.nn.Module,
    mix: Any,
    device: Any,
    pbar: bool = False,
) -> Dict[str, np.ndarray]:
    """
    使用 Hann 窗加权重叠相加执行 Bandit v2 多声道分离。
    Separate multi-channel audio with Bandit v2 using Hann-weighted overlap-add.

    该函数保留输入声道数，逐个声道独立送入单声道 Bandit v2 模型，并返回
    ``speech/music/sfx`` 等 stem 的字典。与逐帧硬拼接相比，重叠相加可显著降低块边界爆音。
    This function preserves the input channel count, sends each channel independently through
    the mono Bandit v2 model, and returns a dictionary such as ``speech/music/sfx``.
    Overlap-add substantially reduces boundary clicks compared with hard chunk concatenation.

    Params：
        config (Any): Bandit v2 配置对象 / Bandit v2 configuration object.
        model (torch.nn.Module): 已加载权重的 Bandit v2 模型 / Bandit v2 model with loaded weights.
        mix (Any): 形状为 ``(channels, time)`` 的 NumPy 数组或张量 / NumPy array or tensor
            with shape ``(channels, time)``.
        device (Any): 推理设备 / Inference device.
        pbar (bool): 是否显示帧级进度条 / Whether to show a frame-level progress bar.

    Returns:
        Dict[str, np.ndarray]: stem 名称到 ``(channels, time)`` 波形的映射 / Mapping from
            stem names to ``(channels, time)`` waveforms.
    """
    mix_tensor = _prepare_mix_tensor(mix)
    device = torch.device(device)
    n_channels, n_samples = (int(mix_tensor.shape[0]), int(mix_tensor.shape[1]))
    chunk_size, hop_size, batch_size = _inference_geometry(config, device=device)
    plan = _build_inference_plan(n_samples, chunk_size, hop_size)
    setup_started = time.perf_counter()

    padded = _pad_with_reflect_fallback(mix_tensor, plan.front_pad, plan.right_pad)
    if int(padded.shape[-1]) != plan.padded_samples:
        raise RuntimeError("Bandit v2 padding length mismatch")

    # unfold 返回视图而不是完整拷贝；后续只选择会影响裁剪区的帧。
    # unfold returns a view rather than a full copy; only frames affecting the crop are selected.
    channel_major_frames = padded.unfold(dimension=-1, size=chunk_size, step=hop_size)
    total_frames = int(channel_major_frames.shape[1])
    first_frame, last_frame = _first_last_relevant_frames(plan, n_samples, total_frames)
    selected_frames = channel_major_frames[:, first_frame : last_frame + 1, :].permute(1, 0, 2)
    n_selected_frames = int(selected_frames.shape[0])
    stems = _resolve_stems(config, model)

    # Keep the accumulator on XPU for short clips to avoid copying every batch
    # back to system memory. A hard memory budget keeps long films / surround
    # mixes on the conservative CPU accumulation path.
    profile_fast = os.environ.get("SURROUND_PERF_PROFILE", "balanced").strip().lower() == "fast"
    overlap_mode = os.environ.get(
        "SURROUND_XPU_OVERLAP_ADD",
        "auto" if profile_fast else "off",
    ).strip().lower()
    if overlap_mode not in ("off", "auto", "on", "1", "true"):
        raise ValueError("SURROUND_XPU_OVERLAP_ADD must be off, auto, or on")
    overlap_bytes = (
        len(stems) * n_channels * plan.padded_samples * 4
        + plan.padded_samples * 4
        + chunk_size * 4
    )
    max_overlap_mb = max(64, int(os.environ.get("SURROUND_XPU_OVERLAP_ADD_MAX_MB", "512")))
    use_device_overlap_add = (
        device.type == "xpu"
        and overlap_mode in ("auto", "on", "1", "true")
        and overlap_bytes <= max_overlap_mb * 1024 * 1024
    )
    if device.type == "xpu" and overlap_mode in ("auto", "on", "1", "true") and not use_device_overlap_add:
        warnings.warn(
            "XPU overlap-add disabled for this clip: estimated accumulator memory "
            f"{overlap_bytes / (1024 * 1024):.1f} MiB exceeds the "
            f"{max_overlap_mb} MiB safety budget. CPU accumulation will be used.",
            RuntimeWarning,
            stacklevel=2,
        )

    accumulation_device = device if use_device_overlap_add else torch.device("cpu")
    try:
        # Hann numerator and overlap denominator use the same device and FP32.
        window = torch.hann_window(chunk_size, dtype=torch.float32, device=accumulation_device)
        result = torch.zeros(
            (len(stems), n_channels, plan.padded_samples),
            dtype=torch.float32,
            device=accumulation_device,
        )
        window_sum = torch.zeros(
            plan.padded_samples,
            dtype=torch.float32,
            device=accumulation_device,
        )
    except RuntimeError as allocation_error:
        if not use_device_overlap_add:
            raise
        warnings.warn(
            f"XPU overlap-add allocation failed; falling back to CPU accumulation: {allocation_error}",
            RuntimeWarning,
            stacklevel=2,
        )
        if hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()
        use_device_overlap_add = False
        accumulation_device = torch.device("cpu")
        window = torch.hann_window(chunk_size, dtype=torch.float32)
        result = torch.zeros((len(stems), n_channels, plan.padded_samples), dtype=torch.float32)
        window_sum = torch.zeros(plan.padded_samples, dtype=torch.float32)

    inference_config = getattr(config, "inference", None)
    inference_amp = getattr(inference_config, "use_amp", getattr(config.training, "use_amp", True))
    use_xpu_gru_precompute = bool(getattr(inference_config, "xpu_gru_precompute", False))
    if device.type == "xpu" and profile_fast:
        # Fast profile A/B-tests native GRU + FP16 AMP as the baseline.
        # The experimental FP32 fused-cell route remains available by explicit opt-in.
        use_xpu_gru_precompute = (
            os.environ.get("SURROUND_FAST_XPU_GRU_PRECOMPUTE", "0").strip().lower()
            in ("1", "true", "on")
        )
    use_amp = bool(getattr(inference_config, "xpu_use_amp", inference_amp)) if device.type == "xpu" else bool(inference_amp) and device.type == "cuda"
    if device.type == "xpu" and profile_fast:
        if getattr(config, "cls", "") == "SFCLocoformerAdapter":
            # The supplied SFC-LoCoformer preset explicitly defaults to FP32.
            # Keep that conservative precision unless the user opts into XPU AMP.
            use_amp = os.environ.get("SURROUND_FAST_SFC_XPU_AMP", "0").strip().lower() in ("1", "true", "on")
        else:
            use_amp = os.environ.get("SURROUND_FAST_XPU_AMP", "1").strip().lower() in ("1", "true", "on")

    if use_xpu_gru_precompute:
        fallback_reason = None
        if device.type != "xpu":
            fallback_reason = "the selected inference device is not an Intel XPU"
        elif not xpu_gru_precompute_backend_available():
            fallback_reason = "the tested PyTorch 2.8.0 XPU runtime/fused GRU operator is unavailable"
        if fallback_reason:
            warnings.warn(
                f"xpu_gru_precompute disabled: {fallback_reason}. Configured AMP policy will be used.",
                RuntimeWarning, stacklevel=2,
            )
            use_xpu_gru_precompute = False
        else:
            use_amp = False
            print("[PERF] XPU GRU precompute=enabled precision=FP32; autocast disabled")

    amp_dtype = torch.float16
    if device.type == "xpu":
        dtype_name = str(getattr(inference_config, "xpu_amp_dtype", "float16")).lower()
        if dtype_name == "bfloat16":
            amp_dtype = torch.bfloat16
        elif dtype_name != "float16":
            warnings.warn(f"Unknown xpu_amp_dtype={dtype_name!r}; falling back to float16", RuntimeWarning)

    setup_seconds = time.perf_counter() - setup_started
    input_transfer_submit_seconds = 0.0
    model_forward_submit_seconds = 0.0
    output_transfer_seconds = 0.0
    overlap_add_submit_seconds = 0.0
    oom_batch_fallbacks = 0
    amp_fallback_used = False
    inference_started = time.perf_counter()

    def _is_xpu_oom(error: RuntimeError) -> bool:
        message = str(error).lower()
        return device.type == "xpu" and any(
            marker in message
            for marker in ("out of memory", "memory allocation", "allocation failed")
        )

    def _forward_model(batch: torch.Tensor) -> torch.Tensor:
        nonlocal use_amp, amp_fallback_used
        try:
            with get_autocast_context(device, enabled=use_amp, dtype=amp_dtype):
                return model(batch)
        except RuntimeError as exc:
            if not (device.type == "xpu" and use_amp and not _is_xpu_oom(exc)):
                raise
            warnings.warn(
                f"{getattr(config, 'cls', 'DnR')} XPU AMP forward failed; retrying in FP32: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            try:
                torch.xpu.synchronize(device)
            except Exception:
                pass
            use_amp = False
            amp_fallback_used = True
            return model(batch)

    def _process_batch(batch_start: int, batch_end: int) -> None:
        nonlocal input_transfer_submit_seconds, model_forward_submit_seconds
        nonlocal output_transfer_seconds, overlap_add_submit_seconds

        transfer_started = time.perf_counter()
        batch = selected_frames[batch_start:batch_end].to(device, non_blocking=True)
        input_transfer_submit_seconds += time.perf_counter() - transfer_started

        model_started = time.perf_counter()
        output = _forward_model(batch)
        expected_shape = (batch_end - batch_start, len(stems), n_channels, chunk_size)
        _validate_model_output(output, expected_shape)
        model_forward_submit_seconds += time.perf_counter() - model_started

        if use_device_overlap_add:
            output_for_accum = output.detach().float()
        else:
            output_transfer_started = time.perf_counter()
            output_for_accum = output.detach().float().cpu()
            output_transfer_seconds += time.perf_counter() - output_transfer_started

        overlap_started = time.perf_counter()
        for local_index in range(batch_end - batch_start):
            frame_index = first_frame + batch_start + local_index
            frame_start = frame_index * hop_size
            frame_end = frame_start + chunk_size
            result[..., frame_start:frame_end] += output_for_accum[local_index] * window
            window_sum[frame_start:frame_end] += window
        overlap_add_submit_seconds += time.perf_counter() - overlap_started

    progress = tqdm(total=n_selected_frames, desc="Separation chunks", leave=False) if pbar else None
    try:
        with (
            xpu_gru_precompute_context(enabled=use_xpu_gru_precompute),
            torch.inference_mode(),
        ):
            batch_start = 0
            while batch_start < n_selected_frames:
                batch_end = min(batch_start + batch_size, n_selected_frames)
                try:
                    _process_batch(batch_start, batch_end)
                except RuntimeError as exc:
                    if not (device.type == "xpu" and _is_xpu_oom(exc)):
                        raise
                    oom_error = exc

                    # Free the long-lived overlap buffers before reducing the
                    # inference batch. This fallback also covers a single-frame
                    # OOM caused by the accumulator rather than model activations.
                    if use_device_overlap_add:
                        warnings.warn(
                            "XPU DnR inference ran out of memory with device overlap-add; "
                            "moving overlap buffers to CPU and retrying.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        try:
                            torch.xpu.synchronize(device)
                        except Exception:
                            pass
                        result = result.cpu()
                        window_sum = window_sum.cpu()
                        window = window.cpu()
                        use_device_overlap_add = False
                        if hasattr(torch.xpu, "empty_cache"):
                            torch.xpu.empty_cache()
                        try:
                            _process_batch(batch_start, batch_end)
                            oom_error = None
                        except RuntimeError as retry_exc:
                            if not _is_xpu_oom(retry_exc):
                                raise
                            oom_error = retry_exc

                    if oom_error is not None and _is_xpu_oom(oom_error) and batch_end - batch_start > 1:
                        oom_batch_fallbacks += 1
                        warnings.warn(
                            f"XPU batch_size={batch_end - batch_start} ran out of memory; "
                            "retrying its chunks individually and using batch_size=1 afterwards.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        try:
                            torch.xpu.synchronize(device)
                        except Exception:
                            pass
                        if hasattr(torch.xpu, "empty_cache"):
                            torch.xpu.empty_cache()
                        batch_size = 1
                        for single_start in range(batch_start, batch_end):
                            _process_batch(single_start, single_start + 1)
                    elif oom_error is not None and _is_xpu_oom(oom_error):
                        raise oom_error

                if progress:
                    progress.update(batch_end - batch_start)
                batch_start = batch_end
    finally:
        if progress:
            progress.close()

    # Synchronize once after the full loop so wall time includes queued XPU work
    # without serializing every batch.
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started

    finalize_started = time.perf_counter()
    separated = _crop_and_package_results(result, window_sum, plan, n_samples, stems)
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    finalize_seconds = time.perf_counter() - finalize_started

    sample_rate = float(getattr(config.audio, "sample_rate", 48000) or 48000)
    duration_seconds = n_samples / sample_rate
    total_seconds = inference_seconds + finalize_seconds
    realtime_factor = total_seconds / duration_seconds if duration_seconds > 0 else 0.0
    print(
        "[PERF] "
        f"engine={getattr(config, 'cls', 'DnR')} profile={'fast' if profile_fast else 'balanced'} "
        f"channels={n_channels} frames={n_selected_frames} "
        f"chunk_s={chunk_size / sample_rate:.2f} hop_s={hop_size / sample_rate:.2f} "
        f"batch={batch_size} amp={use_amp} amp_dtype={amp_dtype} "
        f"gru_precompute={use_xpu_gru_precompute} xpu_overlap_add={use_device_overlap_add} "
        f"accumulator_mib={overlap_bytes / (1024 * 1024):.1f} "
        f"setup_s={setup_seconds:.3f} input_transfer_submit_s={input_transfer_submit_seconds:.3f} "
        f"model_forward_submit_s={model_forward_submit_seconds:.3f} "
        f"output_transfer_s={output_transfer_seconds:.3f} "
        f"overlap_add_submit_s={overlap_add_submit_seconds:.3f} "
        f"inference_s={inference_seconds:.3f} finalize_s={finalize_seconds:.3f} "
        f"total_s={total_seconds:.3f} realtime_factor={realtime_factor:.3f}x"
    )
    return separated
