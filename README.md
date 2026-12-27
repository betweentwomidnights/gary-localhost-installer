# gary4local

this is a control center for running 9 music models directly on your
computer, on Windows, macOS (Apple Silicon) and Linux.

use it with [gary4juce](https://github.com/betweentwomidnights/gary4juce)
to run the models inside your DAW, or from the standalone app.

gary4local is built with Tauri, Rust, and Svelte. the old
PyInstaller/Inno Setup flow remains available in the older branch history.

## update 12/24 - v0.9.1

[download gary4local v0.9.1](https://github.com/betweentwomidnights/gary-localhost-installer/releases/tag/v0.9.1).

ACE Music's runtime couldn't load on macOS 13 or 14. it's built for macOS 13.3
and newer now, so press **update runtime** in the ACE Music row if it wouldn't
start on your mac.

yuey has two new choices for continuing a recording, both in its generation
panel:

- **audio tokenizer** can switch to
  [wannabe v3](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer)
  by ManyOtherFunctions, a 1.7 GB download. in our tests it stayed closer to the
  recording. the two write different music from the same clip, so try both.
- **keep my recording** puts your own audio back over the start of the
  continuation. it's off by default.

both need yuey's new runtime. SA3, stable audio and foundation-1 have a new one
too. each shows **update runtime** until you install it.

ACE Music itself arrived in v0.9.0, two days ago. what it does and how to set it
up is in [CHANGELOG.md](CHANGELOG.md), with the rest of the older release notes.

pair it with [gary4juce v5.2.0](https://github.com/betweentwomidnights/gary4juce/releases/tag/v5.2.0).
headless gary moves to v0.6.1. `gary update` installs it.

## roadmap

- [x] replace jerry, foundation-1 and SA3 with [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp), which already supports LoRA training in native C++
- [x] replace carey with [acestep.cpp](https://github.com/betweentwomidnights/acestep.cpp), including the LoRA workflow
- [x] replace melodyflow and musicgen with [audiocraft.cpp](https://github.com/betweentwomidnights/audiocraft.cpp) (LoRA training? might actually be doable)
- [x] a LoRA training UI for YuE2: **train lora** and **add lora** in the yuey row (v0.7.8). it works, but we're still not happy with the LoRAs we've trained for this model
- [x] produce a macOS build of this project and retire [gary4local-mac](https://github.com/betweentwomidnights/gary-localhost-installer-mac)
- [x] produce a Linux build (Vulkan, amd64 and arm64)
- [ ] launch the web UIs for sa3.cpp, acestep.cpp and yuey.cpp directly from gary4local
- [x] bring darius back as a native service: magenta realtime 3 through [mrt.cpp](https://github.com/betweentwomidnights/mrt.cpp), for renders from gary4juce and live jamming with MRTIPlug2 (v0.8.0)
- [x] add ACE Music beside ACE-Step through [acemusic.cpp](https://github.com/betweentwomidnights/acemusic.cpp) (v0.9.0)
- [x] an opt-in network listener with a pairing token, so gary4juce on another computer can reach headless Gary without Tailscale or SSH ([LAN listener](control-center/runtime-core/README.md#the-lan-listener))

how every native service is packaged and installed is in
[native runtime packages](docs/native-runtime-packages.md).

Use the [headless guide](control-center/runtime-core/README.md) for the current
terminal console. Earlier Linux/ARM64 findings are in
[Linux and headless exploration](docs/linux-headless-exploration.md).

## preview

on a fresh native setup, download the shared components and one generation
precision, then press **start**. start activates that precision and launches
right away: downloads are hash-checked as they arrive, and there is no Python
installation to protect, so no test generation runs first. when more than one
generation precision is downloaded, choose one with **use** in Models.
existing Python installations keep their explicit migration flow, which proves
the C++ runtime with test generations before switching.

install and startup flow:

![gary4local install and startup preview](docs/gary4local-install-startup.gif)

## what lives here

- `control-center/`
  the Tauri + Svelte desktop app that manages the local services, model downloads, installer flow, tray menu, and production runtime sync into the selected runtime storage folder.
- `services/`
  the service manifest that pins every native runtime, plus the old Python
  backends for gary, terry, jerry, carey, foundation and sa3. those aren't used
  in production anymore; [python services](docs/python-services.md) says why
  they're still here.
- `keygen_music_for_installer.wav`
  source loop used to generate the tiny installer music asset. cuz why not?

## services

every service runs on a native GGML runtime built in its own repo.
[native services](docs/native-services.md) has the details, including how each
runtime differs from the project it's based on.

- `gary` / MusicGen: `http://localhost:8000` via [audiocraft.cpp](https://github.com/betweentwomidnights/audiocraft.cpp), a port of Meta's [audiocraft](https://github.com/facebookresearch/audiocraft)
- `terry` / MelodyFlow: `http://localhost:8002` via [audiocraft.cpp](https://github.com/betweentwomidnights/audiocraft.cpp), from [MelodyFlow](https://huggingface.co/spaces/facebook/MelodyFlow)
- `carey` / ACE-Step: `http://localhost:8003` via [acestep.cpp](https://github.com/betweentwomidnights/acestep.cpp), our fork of ServeurpersoCom's port of [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5), with `lego`, `complete`, and `cover` tasks from [ace-lego](https://github.com/betweentwomidnights/ace-lego)
- `acemusic` / ACE Music: `http://localhost:8009` via [acemusic.cpp](https://github.com/betweentwomidnights/acemusic.cpp), a GGML port of [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
- `jerry` / Stable Audio: `http://localhost:8005` via [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp), running [stable-audio-open-small](https://huggingface.co/stabilityai/stable-audio-open-small) and its kickbass and jerry grunge finetunes
- `sa3` / Stable Audio 3: `http://localhost:8006` via [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp), running [stable-audio-3](https://github.com/stability-ai/stable-audio-3)
- `foundation-1`: `http://localhost:8015` via [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp), running [Foundation-1](https://huggingface.co/RoyalCities/Foundation-1)
- `yuey` / YuE2: `http://localhost:8007` via [yuey.cpp](https://github.com/betweentwomidnights/yuey.cpp), a native GGML build of [YuE2](https://github.com/multimodal-art-projection/YuE)
- `darius` / magenta realtime: `http://localhost:8008` via [mrt.cpp](https://github.com/betweentwomidnights/mrt.cpp), a GGML port of [magenta realtime](https://github.com/magenta/magenta-realtime). MRT3 accompanies your audio, and MRT2 plays your midi

## LoRA training

LoRA training lives in gary4local. the service panels open the local trainers,
`ace-train` for carey and `sa3-train` for sa3, both native; the plugin loads the
resulting adapters for generation. see the
[ACE-Step training guide](docs/ace-step-lora-training.md) and
[native services](docs/native-services.md).

## native services

how each runtime differs from its upstream, and the gary4local-specific
behavior that doesn't belong on the front page, is in
[native services](docs/native-services.md).

## repo layout notes

- development runs directly from the repo.
- production syncs the bundled service source into the selected runtime storage folder under `services`.
- on Windows, new installs default runtime storage to `gary4local-data` inside the install folder, so choosing an external install drive also moves service envs, caches, logs, and local models there.
- on a Mac, runtime storage defaults to your Library folder wherever the app is. to use an external drive, keep `gary4local` in Applications and move only its storage: press **storage**, then **choose folder**. the steps are in the [macOS guide](docs/macos-desktop.md#use-an-external-drive).
- `set up all runtimes` installs each shared engine once and offers one CUDA/Vulkan choice on NVIDIA machines before downloading (other machines use Vulkan where available). It does not download models. Open `models` for the services you want to use; download a model and its shared components, then press `use` to select it and finish its checks. Vulkan is a smaller download; CUDA shares its NVIDIA redistributables across engines but still needs an engine-specific backend.
- when uninstalling, `delete settings and default runtime data` also removes `gary4local-data` beside the app, including models, outputs and LoRAs. Custom storage and legacy `%APPDATA%\Gary4JUCE` are kept; check the app's storage settings for their locations before uninstalling and remove those folders manually if no longer needed.
- existing installs keep using `%APPDATA%\Gary4JUCE` when data is already present. the storage button in the app can choose a new folder for the next restart.

## auto-updater

this project has an auto-updater inside the UI. you can read about how that's
handled in the [auto-updater notes](docs/auto-updater.md), or just build it
without one:

```powershell
cd control-center
npm ci
$env:VITE_ENABLE_APP_UPDATER='0'
npm run tauri build
Remove-Item Env:VITE_ENABLE_APP_UPDATER
```

that flag removes the updater UI and manifest checks from the build.

## development

these steps are for Windows. Linux packages are built in CI (see
[Linux desktop](docs/linux-desktop.md)), and building on a Mac is in
[macOS desktop](docs/macos-desktop.md).

prerequisites:

- Windows 10 or 11
- Node.js 20+
- Rust toolchain for Tauri builds
- WebView2
- `ffmpeg` if you want to regenerate the installer audio asset

run the app in development:

```powershell
cd control-center
npm install
npm run tauri dev
```

## production build

build the installer:

```powershell
cd control-center
npm ci
npm run tauri build
```

the build now stages `control-center/src-tauri/resources/services` automatically from the tracked repo `services/` tree, so a clean clone doesn't need a pre-populated bundled-services folder or extra `bash` / `rsync` tooling just to package the app.

if you want a build that hides the experimental Terry Flash Attention toggle entirely, set the feature flag before building:

```powershell
cd control-center
npm ci
$env:VITE_ENABLE_MELODYFLOW_FA2_TOGGLE='0'
npm run tauri build
Remove-Item Env:VITE_ENABLE_MELODYFLOW_FA2_TOGGLE
```

notes:

- `VITE_ENABLE_MELODYFLOW_FA2_TOGGLE` is a build-time flag, not a runtime toggle.
- when this flag is set to `0`, the terry Flash Attention setting is removed from the UI and the packaged app forces MelodyFlow to stay on the standard attention path.
- leaving the flag unset keeps the terry Flash Attention panel available, but the optimization itself still defaults to off unless the user enables it.

artifacts land in:

- `control-center/src-tauri/target/release/bundle/nsis/`
- `control-center/src-tauri/target/release/bundle/msi/`

the current preferred Windows artifact is the NSIS setup executable.

## signing

the Windows installer and the Linux packages aren't code-signed by an OS
vendor. the macOS app is: it's signed with our Developer ID and notarized by
Apple. on every platform, in-app updates and `gary update` use a separate
updater signature checked against the public key built into the app.
for a manual download, compare the file's SHA-256 with the release asset digest.
rebuilding locally isn't expected to produce an identical installer hash.

example:

```powershell
certutil -hashfile .\control-center\src-tauri\target\release\bundle\nsis\gary4local_<version>_x64-setup.exe SHA256
```

## related repos

- plugin frontend: <https://github.com/betweentwomidnights/gary4juce>
- lora examples: <https://github.com/betweentwomidnights/gary-lora-examples>
- darius and the MRTIPlug2 jam apps: <https://github.com/betweentwomidnights/mrt.cpp>
