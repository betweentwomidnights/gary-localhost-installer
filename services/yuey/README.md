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

Open **train lora** in the Yuey service row. Download the
shared Yuey models and a Q4_K_M or BF16 base. Leave Yuey generation stopped
while preparing or fitting a LoRA. Run history is available with generation
stopped, and Control Center starts the training coordinator as needed. Training uses the
installed GPU backend: CUDA or Vulkan, or Metal on a Mac (Yuey v0.3.8 or newer).
Metal training works but is slow for now: an M4 MacBook Air takes about 29
seconds per planner update on 30-second windows, about 13 times a DGX Spark. It uses BF16 when selected and available, otherwise it
prefers Q4_K_M to reduce VRAM use. Q8_0 remains available for generation.

1. Name the LoRA and choose a trigger and a folder of at least two distinct
   WAV or FLAC recordings as long as the training window. A shorter recording
   is skipped (the dataset review lists it), or, with train on full tracks,
   teaches the planner only (Yuey v0.3.8 or newer; earlier runtimes refuse
   it or fail preparation). Each needs a same-name UTF-8 TXT caption with brief genre tags, BPM
   and major or minor key, such as `glitch hop, intricate breakbeat, 88 bpm,
   D minor`.
2. Choose **edit prompts** to write the captions, in the same editor SA3 uses.
   **Auto-label all** captions every recording with Carey's native ACE-Step
   captioner, replacing existing captions. Download the chosen LM, a DiT model
   and the shared VAE in Carey's models. FLAC auto-labeling uses FFmpeg. Review
   the suggested BPM and key before training; a caption without both is
   flagged, and Train stays disabled until every caption has them.
3. For a recording with vocals, add its lyrics in the same editor. They're
   saved as `<song>.lyrics.txt` beside it, with section tags such as `[Verse]`
   and `[Chorus]` on their own lines, as in a lyrics request. Recordings with
   lyrics train as vocal music and the rest as instrumental, so one dataset can
   mix both. Lyrics need Yuey v0.3.6 or newer.
4. Tick **train on full tracks** to have the planner (AR) learn each recording
   from its start, up to the length you set (240 seconds by default), the way
   it writes a whole song. The audio expert keeps its windows. The dialog
   estimates the planner's GPU memory from Yuey's measured table, about
   5.5 GiB for a 4-minute song on CUDA. Each update takes several times
   longer, so a full-track run takes hours. Needs Yuey v0.3.6 or newer.
5. Choose **Train LoRA** to prepare the dataset, fit both experts and register
   the selected pair. The same dialog shows the recording split, disk
   estimate, progress and copyable logs below the settings. The Koan Sound
   recipe starts with 30-second windows and rank 32, AR DoRA at learning rate
   2e-5 for up to 800 updates, NAR LoRA at 3e-5 for 400 updates, AR teacher
   KL 0.2, and heldout evaluations every 100 updates. Each expert keeps the
   checkpoint with the lowest heldout loss. Advanced settings are fixed for
   each run. The style learns from the base model, so it takes any request;
   the plugin's instrumental toggle applies Yuey's instrumental adapter at
   inference, as for any style. (Yuey before v0.3.5 always trained on that
   adapter instead.)
6. Use **Stop and checkpoint** and **Continue run** to resume the same run from
   **Run history**. Completed runs automatically register the selected AR/NAR
   pair and the LoRA's dice-button prompts. **Delete run data** removes a
   run's prepared data, checkpoints and logs; a style it published stays.

The default disk caches optimize update time. Online AR teachers avoid the
teacher cache by adding a forward pass per update. Rolling NAR conditioning
keeps only the next segment and heldout windows, at the cost of regenerating
conditioning. Resident conditioning avoids that cache and keeps both experts
in VRAM. The 166-window Koan Sound run used 12.6 GiB for teachers and 26.1 GiB
for NAR conditioning. The teacher cache is released before NAR conditioning.
The dataset review reports estimated peak disk use and compares conditioning
modes. Registration clears temporary training data by default.

## Add a LoRA

Choose **add lora** in the Yuey service row. Yuey must be stopped while LoRAs
change; refresh the plugin's LoRA menu afterwards.

- **PEFT safetensors trained elsewhere**, either a pair (the semantic and the
  acoustic adapter) or one file covering both, are converted by the runtime's
  `yue2-lora-convert` (Yuey v0.3.5 or newer). Each part's strength is baked in
  at import, so use the ones the author recommends; the plugin's strength
  slider then scales the whole style.
- **A Yuey GGUF** that someone trained or converted already is installed as it
  is, with the `.training.json` beside it when there is one.

Dice prompts can be typed, filled from a dataset folder's captions, or edited
later. The list shows every Yuey style. An import can change a part's strength
(it's converted again from its sources) or be removed (its sources stay). An
installed GGUF can be removed (the original stays). A style trained here can
have its prompts edited, and **delete files** deletes it with its training
run. After a runtime update brings a new converter, **prepare** converts
imports again.

The native run history lives under `yuey/training/runs/` in Gary's storage.
The exported GGUF and its `.training.json` sidecar live in `models/yuey/`.
Clients can refresh `GET /loras` on Yuey's service port or
`GET /yuey/loras` through the paired listener. Use each entry's `name` as
the lookup key, `training.name` as its display label, and
`training.prompts` for prompts. Send the adapter as a `render_loras`
entry. A style whose `training.companion` is `null` takes ordinary requests.
Early styles, whose `training.companion` is an object, were trained on the
instrumental adapter: send those only with instrumental requests, and Yuey
attaches the adapter first.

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
