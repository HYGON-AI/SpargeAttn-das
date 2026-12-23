# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import argparse
import gc
import math
import os
import time
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
from diffusers import WanPipeline
from diffusers.utils import export_to_video
from tqdm import tqdm

from inference_examples.modify_model.modify_wan import set_sparge_wan
from spas_sage_attn.core import DTK_ATTENTION_ARCHS, spas_sage2_attn_meansim_topk_cuda


os.environ["TOKENIZERS_PARALLELISM"]="false"
negative_prompt_1 = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
negative_prompt_2 = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
prompt_path = "evaluate/datasets/video/prompts.txt"
SPARSE_IMAGE_MODEL = "wan2_2-14b"
SPARSE_IMAGE_TOPK = 0.5
SPARSE_IMAGE_PV_THRESHOLD = 50.0


def float2str(x: float) -> str:
    s = str(x)
    return s.replace('.', '_')


def parse_args():
    parser = argparse.ArgumentParser(description="Wan Inference")
    parser.add_argument(
        "--model",
        choices=["wan2_1-1_3b", "wan2_1-14b", "wan2_2-14b"],
        help="Wan model, defaults to wan2_1-1_3b for video generation.",
    )
    parser.add_argument("--mode", choices=["full", "cdfthreshd", "topk"], help="Attention mode, defaults to full.")
    parser.add_argument("--value", type=float, default=None, help="Value of API argument")
    parser.add_argument("--precision", "--gfx936-precision", choices=["int8", "int4", "int8_bf16"], default="int8",
                        help="Set the gfx936/gfx938 Top-K kernel precision (default: int8).")
    parser.add_argument("--start", type=int, default=0, help="Starting prompt id of this run.")
    parser.add_argument("--end", type=int, help="Exclusive end prompt id. Defaults to one prompt for --sparse-image, 12 otherwise.")
    parser.add_argument("--height", type=int, default=None, help="Video height (multiple of 16, e.g. 480).")
    parser.add_argument("--width", type=int, default=None, help="Video width (multiple of 16, e.g. 832).")
    parser.add_argument("--num-frames", type=int, default=None, help="Video frame count (4k + 1, default 81 for 5s @ 16fps).")
    parser.add_argument("--steps", type=int, default=None, help="Denoising inference steps (e.g. 20 for quick verification).")
    parser.add_argument("--pv-threshold", type=float, default=None, help="PV block-skip threshold for Top-K mode (default: 50.0).")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (per-prompt seed is seed + prompt_id).")
    parser.add_argument("--offload", choices=["model", "sequential"], default="model",
                        help="CPU offload strategy for video generation (default: model).")
    parser.add_argument("--save-frames", action="store_true",
                        help="Save raw float16 frame array (.npy) before MP4 encoding.")
    parser.add_argument("--ref-frames", type=str, default=None,
                        help="Reference .npy file or directory to compute PSNR / relative L2 / MAE.")
    image_modes = parser.add_mutually_exclusive_group()
    image_modes.add_argument(
        "--quick-check", action="store_true",
        help="Run one Top-K denoising step on gfx936/gfx938 and save a 256x256 PNG.",
    )
    image_modes.add_argument(
        "--sparse-image", action="store_true",
        help="Generate 512x512 PNGs on gfx936/gfx938 using Wan2.2 A14B, 40 steps, Top-K 0.5, and PV threshold 50.",
    )
    args = parser.parse_args()
    if args.height is not None and (args.height <= 0 or args.height % 16 != 0):
        parser.error("--height must be a positive multiple of 16")
    if args.width is not None and (args.width <= 0 or args.width % 16 != 0):
        parser.error("--width must be a positive multiple of 16")
    if args.num_frames is not None and (args.num_frames < 1 or (args.num_frames - 1) % 4 != 0):
        parser.error("--num-frames must be >= 1 and satisfy (num_frames - 1) % 4 == 0")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be >= 1")
    if (args.sparse_image or args.quick_check) and any(
        x is not None for x in (args.height, args.width, args.num_frames, args.steps)
    ):
        parser.error("--height/--width/--num-frames/--steps cannot be combined with --sparse-image or --quick-check")
    if args.sparse_image:
        if (args.model not in (None, SPARSE_IMAGE_MODEL) or args.mode not in (None, "topk")
                or args.value not in (None, SPARSE_IMAGE_TOPK)):
            parser.error("--sparse-image has fixed --model wan2_2-14b, --mode topk, and --value 0.5")
        args.model, args.mode, args.value = SPARSE_IMAGE_MODEL, "topk", SPARSE_IMAGE_TOPK
    else:
        args.model = args.model or "wan2_1-1_3b"
        args.mode = args.mode or "full"
    if args.end is None:
        args.end = args.start + 1 if args.sparse_image else 12
    if args.quick_check and (args.mode != "topk" or args.value is None or not 0 < args.value <= 1):
        parser.error("--quick-check requires --mode topk and --value in (0, 1]")
    if args.precision in ("int4", "int8_bf16") and args.mode != "topk":
        parser.error(f"--precision {args.precision} requires Top-K mode")
    return args


def check_image_latents(pipe, step, timestep, callback_kwargs):
    if not torch.isfinite(callback_kwargs["latents"]).all().item():
        raise RuntimeError(f"Wan inference found non-finite latents at step {step + 1}")
    return callback_kwargs


def compute_video_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Compute per-frame PSNR and full-clip error metrics in [0, 1]."""
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape}, ref={ref.shape}")
    p = np.clip(pred.astype(np.float64), 0.0, 1.0)
    r = np.clip(ref.astype(np.float64), 0.0, 1.0)
    frame_mse = np.mean((p - r) ** 2, axis=(1, 2, 3))
    frame_psnr = [float("inf") if m == 0.0 else -10.0 * math.log10(float(m)) for m in frame_mse]
    min_idx = int(np.argmin(frame_psnr))
    diff = p - r
    ref_norm = max(float(np.linalg.norm(r)), 1e-12)
    return {
        "mean_psnr": float(np.mean(frame_psnr)),
        "min_psnr": float(frame_psnr[min_idx]),
        "min_psnr_frame": min_idx,
        "rel_l2": float(np.linalg.norm(diff) / ref_norm),
        "mae": float(np.mean(np.abs(diff))),
        "max_abs": float(np.max(np.abs(diff))),
    }


def generation_options(
    is_wan22,
    quick_check,
    sparse_image=False,
    *,
    height=None,
    width=None,
    num_frames=None,
    steps=None,
):
    options = dict(
        height=720 if is_wan22 else 480,
        width=1280 if is_wan22 else 832,
        num_frames=81,
        negative_prompt=negative_prompt_2 if is_wan22 else negative_prompt_1,
        guidance_scale=4.0 if is_wan22 else 5.0,
    )
    if is_wan22:
        options.update(guidance_scale_2=3.0, num_inference_steps=40)
    if quick_check or sparse_image:
        # 保留原来的 guidance，覆盖条件和无条件分支，并继续经过 VAE 解码。
        side = 256 if quick_check else 512
        options.update(height=side, width=side, num_frames=1, num_inference_steps=1 if quick_check else 40,
                       output_type="np", callback_on_step_end=check_image_latents)
    else:
        if height is not None:
            options["height"] = height
        if width is not None:
            options["width"] = width
        if num_frames is not None:
            options["num_frames"] = num_frames
        if steps is not None:
            options["num_inference_steps"] = steps
        options.update(output_type="np", callback_on_step_end=check_image_latents)
    return options

# HIP_VISIBLE_DEVICES=3 python -u -m inference_examples.wan_infer --sparse-image

if __name__ == "__main__":

    args = parse_args()
    save_png = args.quick_check or args.sparse_image
    expandable = "False" if (save_png or args.offload == "model") else "True"
    os.environ.setdefault("PYTORCH_ALLOC_CONF", f"expandable_segments:{expandable},max_split_size_mb:64")

    if args.mode != "full":
        assert args.value is not None, "Must set the value for cdfthreshold or topk."
        dir_name = f"{args.mode}-{float2str(args.value)}"
    else: dir_name = "original"

    with open(prompt_path, "r", encoding="utf-8") as file:
        prompts = file.readlines()
    selected_prompts = [p.strip() for p in prompts[args.start:args.end]]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if save_png:
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") if device == "cuda" else ""
        if arch.split(":", 1)[0] not in DTK_ATTENTION_ARCHS:
            raise SystemExit("Wan image inference requires a gfx936 or gfx938 device")
        if not selected_prompts:
            raise SystemExit("Wan image inference requires at least one selected prompt")
    if args.quick_check:
        selected_prompts = selected_prompts[:1]
        dir_name += "-quick"
    if args.ref_frames is not None and not save_png and not Path(args.ref_frames).exists():
        raise FileNotFoundError(f"Reference frames path not found: {args.ref_frames}")

    if args.model == "wan2_1-1_3b": model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    elif args.model == "wan2_1-14b": model_id = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
    else: model_id = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"

    pipe = WanPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    )

    pv_threshold = args.pv_threshold if args.pv_threshold is not None else SPARSE_IMAGE_PV_THRESHOLD
    topk_attention = partial(spas_sage2_attn_meansim_topk_cuda, precision=args.precision)
    attention_options = {"topk_attention": topk_attention, "pvthreshd": pv_threshold}
    set_sparge_wan(pipe.transformer, mode=args.mode, value=args.value, **attention_options)
    if getattr(pipe, "transformer_2", None) is not None: # Wan2.2
        set_sparge_wan(pipe.transformer_2, mode=args.mode, value=args.value, **attention_options)

    if args.sparse_image or args.offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.vae.decoder_chunk_size = 1

    is_wan22 = args.model == "wan2_2-14b"
    options = generation_options(
        is_wan22, args.quick_check, args.sparse_image,
        height=args.height, width=args.width, num_frames=args.num_frames, steps=args.steps,
    )
    steps_val = options.get("num_inference_steps")
    steps_tag = f"{steps_val}step" if steps_val is not None else "defaultstep"
    if args.sparse_image:
        dir_name = (f"sparge-{args.precision}-{dir_name}-pv{pv_threshold:g}-image-"
                    f"{options['width']}x{options['height']}-{options['num_inference_steps']}step")
    elif not args.quick_check:
        size_tag = f"{options['width']}x{options['height']}-{options['num_frames']}f-{steps_tag}"
        if args.mode == "full":
            dir_name = f"{dir_name}-{size_tag}"
        else:
            dir_name = f"sparge-{args.precision}-{dir_name}-pv{pv_threshold:g}-{size_tag}"
    video_fps = 16 if is_wan22 else 15
    video_dir = f"inference_examples/videos/{args.model}/{dir_name}"
    os.makedirs(video_dir, exist_ok=True)

    for local_i, prompt in tqdm(enumerate(selected_prompts), total=len(selected_prompts)):
        global_i = args.start + local_i
        gen = torch.Generator(device=device).manual_seed(args.seed + global_i)
        amp_ctx = torch.autocast("cuda", torch.bfloat16, cache_enabled=False) if device == "cuda" else nullcontext()
        t0 = time.perf_counter()
        with torch.inference_mode(), amp_ctx:
            output = pipe(prompt=prompt, generator=gen, **options).frames[0]
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

        if save_png:
            from PIL import Image

            expected_shape = (options["num_frames"], options["height"], options["width"], 3)
            frames = torch.as_tensor(output)
            if frames.shape != expected_shape or not torch.isfinite(frames).all().item():
                raise RuntimeError(f"Wan image inference produced invalid frames, shape={tuple(frames.shape)}")
            pixels = frames[0].clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
            output_path = Path(video_dir) / f"{global_i}.png"
            if args.sparse_image and output_path.exists():
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                output_path = output_path.with_stem(f"{global_i}-{stamp}")
            with output_path.open("xb" if args.sparse_image else "wb") as output_file:
                Image.fromarray(pixels).save(output_file, format="PNG")
            print(f"Saved PNG: {output_path} ({elapsed_s:.2f}s)", flush=True)
        else:
            frames_np = np.asarray(output)
            expected_shape = (options["num_frames"], options["height"], options["width"], 3)
            if frames_np.shape != expected_shape or not np.isfinite(frames_np).all():
                raise RuntimeError(f"Wan video inference produced invalid frames, shape={frames_np.shape}")
            if args.save_frames:
                frames_path = Path(video_dir) / f"{global_i}.npy"
                np.save(frames_path, frames_np.astype(np.float16))
                print(f"Saved frames: {frames_path}", flush=True)
            if args.ref_frames is not None:
                ref_base = Path(args.ref_frames)
                ref_path = (ref_base / f"{global_i}.npy") if ref_base.is_dir() else ref_base
                if not ref_path.is_file():
                    raise FileNotFoundError(f"Reference frames not found: {ref_path}")
                ref_np = np.load(ref_path)
                metrics = compute_video_metrics(frames_np, ref_np)
                print(
                    f"[Metrics prompt={global_i}] mean_PSNR={metrics['mean_psnr']:.2f}dB "
                    f"min_PSNR={metrics['min_psnr']:.2f}dB (frame {metrics['min_psnr_frame']}) "
                    f"rel_L2={metrics['rel_l2'] * 100:.3f}% MAE={metrics['mae']:.5f} "
                    f"max_abs={metrics['max_abs']:.5f}",
                    flush=True,
                )
            mp4_path = f"{video_dir}/{global_i}.mp4"
            export_to_video(frames_np, mp4_path, fps=video_fps)
            print(f"Saved MP4: {mp4_path} ({elapsed_s:.2f}s, {options['num_frames']}f @ {video_fps}fps)", flush=True)
        del output
        gc.collect()
        torch.cuda.empty_cache()
