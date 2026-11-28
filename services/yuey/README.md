# yuey

yuey is gary4local's first native service. It has no Python environment and
no source in this folder: gary4local downloads a prebuilt
[yuey.cpp](https://github.com/betweentwomidnights/yuey.cpp) `yue2-server`
package for the machine's GPU and runs it on port 8007.

- `native/` holds the downloaded runtime. The service's "install runtime"
  button fills it: the core package plus one GPU backend, checked against the
  SHA-256 pinned in `services/manifests/services.json`. yuey uses CUDA on
  NVIDIA and Vulkan on AMD and Intel; Vulkan stays available on NVIDIA from
  the yuey panel, but stalls on long renders there.
- The GGUF models live under the runtime storage's `models/yuey/` and come
  from [thepatch/YuE2-3B-GGUF](https://huggingface.co/thepatch/YuE2-3B-GGUF).
  The model weights are CC BY-NC 4.0.

This folder is tracked so that app updates, which replace every bundled
service folder, keep `native/` in place instead of deleting yuey outright.

## Train a LoRA in Control Center

On Windows and Linux, open **train lora** in the Yuey service row. Download the
shared Yuey models and a Q4_K_M or BF16 base. Leave Yuey generation stopped
while preparing or fitting a LoRA. Run history is available with generation
stopped, and Control Center starts the training coordinator as needed. Training uses the
installed GPU backend. It uses BF16 when selected and available, otherwise it
prefers Q4_K_M to reduce VRAM use. Q8_0 remains available for generation.

1. Name the LoRA and choose a trigger and a folder of at least two distinct
   instrumental WAV or FLAC recordings. Each needs a same-name UTF-8 TXT
   caption with brief genre tags, BPM and major or minor key, such as
   `glitch hop, intricate breakbeat, 88 bpm, D minor`.
2. Use **Review captions and auto-label** to inspect or edit the TXT files.
   **Auto-label missing** uses Carey's native ACE-Step captioner and keeps
   existing captions. Download the chosen LM, a DiT model and the shared VAE
   in Carey's models. FLAC auto-labeling uses FFmpeg. Review the suggested BPM
   and key before preparing.
3. Choose **Train LoRA** to prepare the dataset, fit both experts and register
   the selected pair. The same dialog shows the recording split, disk
   estimate, progress and copyable logs below the settings. The Koan Sound
   recipe starts with 30-second windows and rank 32, AR DoRA at 2e-5 for up to
   800 updates, NAR LoRA at 3e-5 for 400 updates, AR teacher KL 0.2, and heldout
   evaluations every 100 updates. Advanced settings are fixed for each run.
   By default the style learns from the base model, so it takes any request,
   instrumental or with lyrics. **Train on the instrumental companion**, under
   advanced training, learns it on top of Yuey's instrumental adapter
   instead, for an instrumental dataset whose style keeps adding vocals. That
   style then renders only instrumental requests. The choice needs Yuey
   v0.3.5 or newer; an older runtime always trains on the companion.
4. Use **Stop and checkpoint** and **Continue run** to resume the same run from
   **Run history**. Completed runs automatically register the selected AR/NAR
   pair and the LoRA's dice-button prompts.

The default disk caches optimize update time. Online AR teachers avoid the
teacher cache by adding a forward pass per update. Rolling NAR conditioning
keeps only the next segment and heldout windows, at the cost of regenerating
conditioning. Resident conditioning avoids that cache and keeps both experts
in VRAM. The 166-window Koan Sound run used 12.6 GiB for teachers and 26.1 GiB
for NAR conditioning. The teacher cache is released before NAR conditioning.
The dataset review reports estimated peak disk use and compares conditioning
modes. Registration clears temporary training data by default.

The native run history lives under `yuey/training/runs/` in Gary's storage.
The exported GGUF and its `.training.json` sidecar live in `models/yuey/`.
Clients can refresh `GET /loras` on Yuey's service port or
`GET /yuey/loras` through the paired listener. Use each entry's `name` as
the lookup key, `training.name` as its display label, and
`training.prompts` for prompts. Send the adapter as a `render_loras`
entry. A style whose `training.companion` is an object was trained on the
companion: send it only with instrumental requests, and Yuey attaches the
companion first. A style whose `training.companion` is `null` takes ordinary
requests.

## Local runtime development

For development against a local build instead of a published package:

```powershell
$env:GARY4LOCAL_NATIVE_DIR_YUEY = "C:\dev\yue2.cpp\build-cuda\bin\Release"
# optional; defaults to auto
$env:GARY4LOCAL_NATIVE_BACKEND_YUEY = "cuda"
```

Or, to exercise the full install flow before a release exists, point
gary4local at the output of yuey.cpp's `ci\package-windows.ps1`:

```powershell
$env:GARY4LOCAL_NATIVE_PACKAGE_DIR = "C:\dev\yue2.cpp\dist"
```
