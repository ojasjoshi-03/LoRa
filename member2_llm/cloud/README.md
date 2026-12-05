# M6-B4 Cloud Execution Package

This package prepares one resource-gated FP32 TinyLlama DPO step. A Colab Tesla T4 run completed one step and passed the adapter, base, and reference checks. The held-out loss increased in this single-pair experiment. [Imported checkpoint report](../results/M6B4_TINYLLAMA_DPO_RESULTS.md)

## Portability audit

| Component | Finding and cloud support |
| --- | --- |
| Guarded runner | The original entry point uses Windows `GlobalMemoryStatusEx` and `GetProcessMemoryInfo`, and loads the cached checkpoint on CPU. That entry point and its safety thresholds remain in place. The separate Linux entry point reads host and cgroup RAM, checks CUDA VRAM, and monitors host memory during a single worker process. |
| Model loader | The local runner resolves TinyLlama from the machine's offline cache. The cloud entry point fetches the pinned public checkpoint into a runtime-local directory and passes that directory to the same loader. CUDA places the base directly on one explicit GPU. Explicit CPU mode uses the same FP32 budget. |
| Local DPO trainer and objective | The trainer already derives device placement from the LoRA parameters. The objective constructs masks and scores on that device. Both are reused unchanged. Reference scores are precomputed under no-grad from the initially loaded SFT adapter, with no second model. |
| Preference data and schema | The existing dataset parser reads the bundled local JSON. The same adapter schema verifies the 88 named FP32 tensors, their shapes and 1,126,400 parameters. Package-only initialization files avoid the repository's eager Flower and SFT imports. |
| Dependencies | The Colab manifest pins the tested Hugging Face stack. The Windows requirements contain an editable Windows path and a CPU-local dependency set. The notebook constrains Colab's installed PyTorch, torchvision and torchaudio, then checks the Torch build and CUDA availability again. |

## Run privately on Colab

1. Open `EDI_TinyLlama_DPO_Training.ipynb` privately and select **Runtime → Change runtime type → GPU**. A free GPU is subject to availability. No paid plan is required by the package. [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)
2. Run the upload cell and select `M6B4_TinyLlama_DPO_Colab_v2.zip`. Extract the bundle into the ephemeral runtime. The notebook does not request a repository remote, token, or Drive mount.
3. Run the hardware and dependency cells. Keep `DEVICE = "cuda:0"` for an assigned GPU, or explicitly choose `"cpu"` if its guard passes. The notebook checks the preinstalled PyTorch rather than replacing it.
4. Run preflight. It checks available resources before acquiring the pinned public model, then checks its header, the saved adapter schema, and tokenization of the selected genuine train and held-out pairs. Proceed only on **READY**.
5. Run the training cell once. The worker uses seed 42, beta 0.1, one pair per batch, a 128-token cap, one optimizer step, and one held-out pair. The attempt marker prevents a second optimizer attempt in the same run directory.
6. Run the download cell. The result ZIP contains the preflight record, measured JSON, and experiment report. On PASS, it also contains the separate DPO adapter weights and config. Return the adapter to a new local directory such as `member2_llm/outputs/adapters/m6b4_cloud_dpo` and the evidence to new paths under `outputs/metrics` and `results`.

## TorchAO compatibility

The first Colab attempt failed when pinned PEFT 0.20.0 encountered optional TorchAO 0.10.0. Removing TorchAO from the Colab runtime allowed the subsequent FP32 step to complete with the same recorded PyTorch and Hugging Face versions. The updated notebook and runner read the optional package's version metadata before PEFT or model loading. Absent TorchAO passes this check. PEFT's minimum for an installed TorchAO is 0.16.0.

If the check blocks, run `!python -m pip uninstall -y torchao` in the **Colab runtime**, then rerun the dependency cell and preflight. This FP32 experiment does not require TorchAO. The compatibility check does not install or remove packages automatically. [Failed attempt](../outputs/cloud/m6b4_cloud_failed_torchao/measured_metrics.json) · [Successful retry](../outputs/cloud/m6b4_cloud_success/measured_metrics.json)

## Resource requirements and risks

- **Host RAM:** At least **8.10 GiB free** in a typical runtime, calculated as 4.10 GiB FP32 base weights, 2 GiB workspace, and at least 2 GiB system reserve. The reserve is 15% of effective RAM if that is higher. The gate takes account of any detected Linux memory cgroup limit.
- **GPU VRAM:** At least **7.10 GiB free** on one GPU for CUDA mode. This budgets 4.10 GiB of FP32 weights, 2 GiB of workspace, and 1 GiB of device reserve. A GPU with 12–16 GiB total gives more margin. These are planning thresholds, not measured cloud peaks.
- **Disk:** At least **5 GiB free**. The pinned public TinyLlama checkpoint is a roughly 2.2 GB download. [Pinned TinyLlama checkpoint](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6)
- The run uses FP32 without quantization, mixed precision, or TF32. CUDA uses deterministic algorithms and eager attention. An unsupported deterministic kernel, package incompatibility, allocation failure, or runtime interruption can stop a future run. The Windows run stopped at its RAM gate. The successful Colab run recorded 4,778,498,048 bytes peak CUDA allocation and 4,857,004,032 bytes reserved.
- The private bundle contains the project SFT adapter and its validated Anthropic HH-RLHF subset. The subset retains its MIT license and source attribution. Keep both input and result ZIPs private. [Anthropic dataset card](https://huggingface.co/datasets/Anthropic/hh-rlhf)

To rebuild locally without installing dependencies, run `python -B -m cloud.build_colab_package` from `member2_llm`. The builder uses an exact allowlist and refuses to overwrite an existing ZIP.
