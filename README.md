# SpargeAttention

## Upstream Attribution & HCU Adaptation

This repository (`SpargeAttn-das`) is a derivative project adapted for HCU (`gfx936`, `gfx938`, `gfx92a`) platforms.

- **Upstream Project**: SpargeAttn
- **Upstream Repository**: https://github.com/thu-ml/SpargeAttn
- **Upstream Branch**: `main`
- **Upstream Baseline Commit**: `ae5b629ebb41e41f86b3ea2ab5a3283f13ac151a`
- **Upstream License**: `Apache-2.0`
- **Modifications**: Modified by Hygon Information Technology Co., Ltd. (2026) to add HCU (`gfx936`/`gfx938`/`gfx92a`) kernel and runtime support.

For license and attribution details, see [LICENSE](./LICENSE), [NOTICE](./NOTICE), and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

## Recommended API
We highly recommend using the `spas_sage2_attn_meansim_topk_cuda` and `block_sparse_sage2_attn_cuda` APIs. They are plug-and-play and customizable:

The five attention APIs default to `tensor_layout="NHD"` (`[batch, sequence, heads, head_dim]`) and `output_dtype=torch.bfloat16`. Pass `tensor_layout="HND"` for `[batch, heads, sequence, head_dim]` tensors and `output_dtype=torch.float16` for FP16 output.

### Plug-and-Play API
```python
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

attn_output = spas_sage2_attn_meansim_topk_cuda(q, k, v, topk=0.5, is_causal=False)
```
You can adjust `topk` to balance between attention accuracy (higher `topk` is more accurate) and sparsity (lower `topk` is more sparse). 


### Customize your Block-Sparse Mask

```python
from spas_sage_attn import block_sparse_sage2_attn_cuda

attn_output = block_sparse_sage2_attn_cuda(q, k, v, mask_id=block_mask)
```

In this API, we **support computing attention in any block sparse mask per attention head**. Specifically, the per-head attention mask `mask_id` has shape `(batch_size, num_heads, ⌈seq_len / 128⌉, ⌈seq_len // 64⌉)` and consists of `0` and `1`. Currently, the block size is 128×64.

---
The official implementation of [SpargeAttn](https://arxiv.org/abs/2502.18137), a universal training-free sparse attention accelerating language, image, and video models.

<div align="center"> <h2>SpargeAttention: Accurate and Training-free Sparse Attention<br>Accelerating Any Model Inference</h2> <a href="https://huggingface.co/papers/2502.18137"> <img src="https://img.shields.io/static/v1?label=Daily%20papers&message=HuggingFace&color=yellow" alt="Daily papers: HuggingFace"> </a> <a href="https://arxiv.org/abs/2502.18137"> <img src="https://img.shields.io/badge/arXiv-2502.18137-b31b1b.svg" alt="arXiv:2502.18137"> </a> </div> 

<div align="center">
    <a href="https://jt-zhang.github.io/" target="_blank">Jintao Zhang</a><sup></sup> | 
    <a href="https://xiang-cd.github.io/cv" target="_blank">Chendong Xiang</a><sup></sup> | 
    <a href="https://github.com/jason-huang03" target="_blank">Haofeng Huang</a><sup></sup> | 
    <a href="https://haochengxi.github.io/" target="_blank">Haocheng Xi</a><sup></sup> |
    <a href="" target="_blank">Jia Wei</a><sup></sup> | 
    <a href="https://ml.cs.tsinghua.edu.cn/~jun/index.shtml" target="_blank">Jun Zhu</a><sup></sup> |
    <a href="https://ml.cs.tsinghua.edu.cn/~jianfei" target="_blank">Jianfei Chen</a><sup></sup>
</div>

<!-- Jintao Zhang, Chendong Xiang, Haofeng Huang, Haocheng Xi, Jia Wei, Jun Zhu, Jianfei Chen -->

<br>

<p align="center">
<img src="./assets/speed_comparison.png" width="81%" alt="speed comparison.">
</p>

<p align="center">
<img src="./assets/overview.png" width="90%" alt="overview.">
</p>

## Project Updates
- **Please use the `spas_sage2_attn_meansim_topk_cuda` and `block_sparse_sage2_attn_cuda` APIs.**
- [2025-07]: Release a Triton Kernel example. 
- [2025-06]: SpargeAttn based on [SageAttention2++](https://arxiv.org/abs/2505.21136) is released.
- [2025-05]: Add a **very simple usage without tuning or calibration**: `o = spas_sage2_attn_meansim_topk_cuda(q, k, v)`.
- [2025-05]: 🎉SpargeAttn and [SageAttention2](https://github.com/thu-ml/SageAttention) are accepted by ICML 2025!
- [2025-03] Support high acceleration on more GPUs, e.g., H100.

## Installation
### Base environment
+ `python>=3.9`   , `torch>=2.3.0`
- `CUDA`:
  + `>=12.8` for Blackwell, `>=12.4` for fp8 support on Ada, `>=12.3` for fp8 support on Hopper, `>=12.0` for Ampere


### Install Package

```bash
pip install ninja   # for parallel compilation
python setup.py install   # or pip install -e .
```


## Available API
- `spas_sage2_attn_meansim_topk_cuda`: SpargeAttn based on [SageAttention2](https://github.com/thu-ml/SageAttention) that **we recommend using.**

- `spas_sage2_attn_meansim_cuda`: SpargeAttn based on [SageAttention2](https://github.com/thu-ml/SageAttention) that we do not recommend.

- `spas_sage_attn_meansim_topk_cuda`: SpargeAttn based on [SageAttention](https://github.com/thu-ml/SageAttention) that **we recommend using.**

- `spas_sage_attn_meansim_cuda`: SpargeAttn based on [SageAttention](https://github.com/thu-ml/SageAttention) that we do not recommend.



## Usage
### Plug-and-Play Usage
For existing HND FP16 calls to `torch.nn.functional.scaled_dot_product_attention`, pass the layout and output dtype explicitly:
```diff
import torch
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

- attn_output = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
+ attn_output = spas_sage2_attn_meansim_topk_cuda(
+     q, k, v, topk=0.5, is_causal=False, tensor_layout="HND", output_dtype=torch.float16,
+ )
```


## Plug-and-Play API
```python
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

attn_output = spas_sage2_attn_meansim_topk_cuda(q, k, v, topk=0.5, is_causal=False)
```
You can adjust `topk` to balance between attention accuracy (higher `topk` is more accurate) and sparsity (lower `topk` is more sparse). 

### DTK build for gfx936, gfx938 and gfx92a

The DTK build compiles all three architectures into one `_qattn` extension by default. Set `SPARGE_GFX_ARCHS=gfx938` for a single target, or set `PYTORCH_ROCM_ARCH` when `SPARGE_GFX_ARCHS` is unset. The architecture list accepts spaces, commas, or semicolons as separators. The build prefers DTK `aicc` when available.

### Variable-length batches on gfx936, gfx938 and gfx92a

On gfx936, gfx938 and gfx92a, use `spas_sage2_attn_meansim_topk_cuda` with `precision="int8"` (default), `"int8_bf16"`, or `"int4"`. On gfx938 and gfx92a only, `precision="int8_fp8"` uses INT8 Q/K and E4M3FN probabilities and V with FP32 accumulation. This mode requires head dimension 128, supports FP16/BF16 inputs and outputs, and uses per-head, per-channel V scales without centering. To select blocks by CDF, pass `topk=None` and set `cdfthreshd`. The other four attention entry points require NVIDIA CUDA.

Concatenate tokens from each sequence along the first dimension. Pass packed Q of shape `(total_q, query_heads, head_dim)` and packed K/V of shape `(total_k, kv_heads, head_dim)`. Each `cu_seqlens` tensor is a contiguous `torch.int32` prefix sum of shape `(batch_size + 1,)`, starting at zero and ending at the corresponding total. Both prefix sums can be on CPU or on the Q/K/V device.

```python
attn_output = spas_sage2_attn_meansim_topk_cuda(
    q, k, v, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
    precision="int8", topk=0.5,
)
```

The output has the same packed shape and token order as Q and defaults to `torch.bfloat16`. The prefix sums define the packed layout. Sparsity, when requested, is the fraction of eligible blocks omitted across the batch. Empty KV sequences produce zero output for their Q tokens. INT8 supports different Q and KV lengths within a sequence. INT4 requires equal lengths when both are nonempty. Each KV sequence can contain up to 65536 tokens. On gfx936, gfx938 and gfx92a, `is_causal=True` aligns the last Q token with the last K token, as in FlashAttention. If Q is longer than KV, the leading query rows with no visible keys produce zero output.


## Customize your Block-Sparse Mask API

```python
from spas_sage_attn import block_sparse_sage2_attn_cuda

attn_output = block_sparse_sage2_attn_cuda(q, k, v, mask_id=block_mask)
```

In this API, we **support computing attention for any block-sparse mask per attention head**. Specifically, the per-head attention mask `mask_id` has shape `(batch_size, num_heads, ⌈seq_len / 128⌉, ⌈seq_len // 64⌉)` and consists of `0` and `1`. Currently, the block size is 128×64.

<!-- 
### CogVideoX

Tuning:  
```bash
# sequential tuning
python evaluate/cogvideo_example.py  --use_spas_sage_attn --model_out_path evaluate/models_dict/CogVideoX-2b_0.06_0.07.pt --tune

# parallel tuning, this will use all gpu available on the machine 
python evaluate/cogvideo_example.py  --use_spas_sage_attn --model_out_path evaluate/models_dict/CogVideoX-2b_0.06_0.07.pt --tune --parallel_tune
```

Inference:  
```bash
# `--compile` is optional and will slow the first time inference.
python evaluate/cogvideo_example.py  --use_spas_sage_attn --model_out_path evaluate/models_dict/CogVideoX-2b_0.06_0.07.pt --compile
```

> **Note:**
We provide pre-tuned hyper-parameters `CogVideoX-2b_0.06_0.07.pt` that allow running the inference script directly. However, for better performance in both speed and quality, we recommend re-tuning because the provided hyper-parameters are tuned with SpargeAttn based on SageAttention, whereas the default API is based on SageAttention2 now.

> **Note:**
`--compile` is optional and will further accelerate video generation but bring an overhead for the first video generation.

### LLama
The tuning and inference usage is similar to CogVideoX.

### Supported models
Here’s a list of the tuned models so far, go to [hugginface](https://huggingface.co/Xiang-cd/sparge-attention-model-zoo) to see all tuned ckpt. 
Our approach is universal, and we warmly welcome contributions! Feel free to submit a pull request to support more models. 🚀

| model name | example script | tuned ckpt |
| ---- | ---- | ---- |
| CogVideoX-2b | evaluate/cogvideo_example.py | [link](https://huggingface.co/Xiang-cd/sparge-attention-model-zoo/blob/main/cogvideox-2b/CogVideoX-2b_0.06_0.07.pt)
| want2v-1.3B  | evaluate/wan_example.py | [link](https://huggingface.co/Xiang-cd/sparge-attention-model-zoo/tree/main/want2v-1.3B)
| Flux  | evaluate/flux_example.py  | TBD 

-->

<!-- 
## Performance
![Local Image](./assets/exp_table.png)
> **Note:** All experiments in the above Table and our paper used SpargeAttn based on SageAttention. An updated implementation based on SageAttention2, is available now. **It further offers a 30% speedup.**
<br>



<table>
  <tr>
    <td align="center">
      <img src="./assets/more_mochi_example.png" width="55%" alt="End-to-end video generation on Mochi.">
      <br>
      The quality of video generation on Mochi.
    </td>
    <td align="center">
      <img src="./assets/niah128k.png" width="100%" alt="End-to-end performance of NIAH.">
      <br>
      End-to-end performance of NIAH.
    </td>
  </tr>
</table>
-->

<!-- <img src="./assets/visible_image.png" width="80%" alt="image generation."> -->



## License & Third-Party Notices

This project is licensed under the Apache License, Version 2.0. See [LICENSE](./LICENSE) and [NOTICE](./NOTICE) for details.

Upstream and inherited third-party component notices are listed in [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).

## Citation

```
@inproceedings{zhang2025spargeattn,
  title={Spargeattn: Accurate sparse attention accelerating any model inference},
  author={Zhang, Jintao and Xiang, Chendong and Huang, Haofeng and Wei, Jia and Xi, Haocheng and Zhu, Jun and Chen, Jianfei},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}

@article{zhang2026spargeattention2,
  title={SpargeAttention2: Trainable Sparse Attention via Hybrid Top-k+ Top-p Masking and Distillation Fine-Tuning},
  author={Zhang, Jintao and Jiang, Kai and Xiang, Chendong and Feng, Weiqi and Hu, Yuezhou and Xi, Haocheng and Chen, Jianfei and Zhu, Jun},
  journal={arXiv preprint arXiv:2602.13515},
  year={2026}
}

@inproceedings{zhang2025sageattention,
  title={SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference Acceleration}, 
  author={Zhang, Jintao and Wei, Jia and Zhang, Pengle and Zhu, Jun and Chen, Jianfei},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}

@inproceedings{zhang2024sageattention2,
  title={Sageattention2: Efficient attention with thorough outlier smoothing and per-thread int4 quantization},
  author={Zhang, Jintao and Huang, Haofeng and Zhang, Pengle and Wei, Jia and Zhu, Jun and Chen, Jianfei},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}
```
