# native runtime packages

this is the contract between the GGML service repos and gary4local: what a
service release has to contain, what its executable has to do, and how
gary4local finds, checks and installs it. yuey ([yuey.cpp](https://github.com/betweentwomidnights/yuey.cpp))
is the first service built this way, and it's the reference implementation.
sa3.cpp, audiocraft.cpp and acestep.cpp follow the same pattern as they come
over. when a service needs something this doesn't cover, change this document
first, then the repos.

The canonical versions, platform URLs and checksums live in
`services/manifests/services.json`. The SA3 bundle serves SA3, stable-audio and
Foundation; the Audiocraft bundle serves Gary and MelodyFlow. Yuey and ACE-Step
have their own native packages. Desktop migration
validates and activates a native runtime per storage profile before cleanup.

## who owns what

### Linux packages

every service release also carries Linux packages: a core and a Vulkan zip for
`linux-x64` and `linux-arm64`, plus `SHA256SUMS-linux-x64` and
`SHA256SUMS-linux-arm64`, on the same release as Windows. the service repo's
`release.yml` builds them from the release tag (its `linux` job calls
`linux-packaging.yml`), checks the tag matches the project version, then attests
and attaches them. a tagged `platforms=linux` dispatch attaches Linux to a
release that's missing it.

`pin_native_release.mjs` reads the Linux sums alongside `SHA256SUMS` and pins
both. releases from before this (yuey.cpp v0.3.1, audiocraft.cpp v0.1.4) put
their Linux packages on a separate `linux-vX.Y.Z-preview.N` prerelease; those
pins stay until the service's next release, when the script moves them onto
the release itself. a Linux install's identity includes its core and backend
hashes, so a new package of the same engine version still counts as an update.

Linux is Vulkan only. there's no Linux CUDA package, and CPU generation isn't a
distribution or validation target; CPU libraries are there to support GPU
pipelines.
The headless installer verifies the same manifest pins and probes before activation. Local archives can be used for development.

On Windows, a headless profile whose runtime executable would exceed the
launch path limit uses a shorter folder name derived from both package hashes.
An affected profile can use `gary install` again with its existing package
cache and model settings.


- **each service repo** builds and publishes its own packages from a GitHub
  release: `ci/package-windows.ps1` does the building and
  `.github/workflows/release.yml` runs it. yuey's side, with its release
  checklist, is [packaging](https://github.com/betweentwomidnights/yuey.cpp/blob/main/docs/packaging.md).
- **gary-localhost-installer** hosts the shared CUDA runtime as its own release
  and pins every package by URL and SHA-256 in `services/manifests/services.json`.
- **gary4local** reads the manifest, picks a backend for the machine's GPU,
  downloads and verifies the packages, unpacks them, and checks the result runs
  before it calls a runtime installed.

nothing is ever compiled on a user's machine, and nothing is downloaded without
a hash to check it against.

## what a service release contains

one GitHub release per version, tagged `vX.Y.Z`, with these assets:

| asset | contents |
|---|---|
| `<service>-vX.Y.Z-windows-x64-core.zip` | the server executable (and any CLI tools), the service's own DLLs, `ggml.dll`, `ggml-base.dll`, every `ggml-cpu-*.dll` variant, the Visual C++ runtime (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `vcomp140.dll`), `LICENSE`, `LICENSE-ggml.txt`, `THIRD_PARTY_NOTICES.md`, `BUILD-INFO.json` |
| `<service>-vX.Y.Z-windows-x64-cuda.zip` | `ggml-cuda.dll`, nothing else |
| `<service>-vX.Y.Z-windows-x64-vulkan.zip` | `ggml-vulkan.dll`, nothing else |
| `<service>-vX.Y.Z-windows-x64-standalone.zip` | core, both backends and the CUDA runtime in one folder, for people running the service on its own. gary4local never downloads it. |
| `SHA256SUMS` | `<sha256>  <file name>` per zip, LF line endings, no BOM, so `sha256sum -c` works on it |

`<service>` is the name the service goes by in gary4local (`yuey`), not
necessarily its repo's name.

the split is the whole trick. ggml loads backend DLLs from the executable's
folder, so unpacking core plus one backend zip into the same folder is all the
backend selection there is. an NVIDIA machine and an AMD machine run the same
executable with a different DLL beside it.

the zips are flat, with no folder inside. core goes down first and the backend
unpacks over it. a backend DLL must never be in core (the package script fails
the build if one leaks), because it would load on every machine.

`BUILD-INFO.json` says where a package came from, without needing the release
page:

```json
{
  "service": "yuey",
  "version": "v0.2.0",
  "commit": "<the service repo's commit>",
  "ggml_commit": "<the ggml submodule's commit>",
  "dirty": false,
  "platform": "windows-x64",
  "backends": ["cuda", "vulkan"],
  "cuda": "12.8.1",
  "vulkan_sdk": "1.4.350.0",
  "built_utc": "2026-09-29T21:18:02Z"
}
```

`dirty: true` means someone packaged a checkout with local changes by hand. CI
never produces one, and one should never be pinned.

## how the packages are built

every service builds the same way, so one gary4local install path works for
all of them:

- `GGML_NATIVE=OFF`, `GGML_BACKEND_DL=ON`, `GGML_CPU_ALL_VARIANTS=ON`. nothing
  is tuned to the machine that built it, and the CPU backend picks its own
  instruction set at load time.
- no CUDA architecture list, so ggml's portable default covers Maxwell through
  Blackwell.
- CUDA 12.8.1 and Vulkan SDK 1.4.350.0, on GitHub's `windows-2022` runner with
  Visual Studio 2022. the CUDA toolkit's MSBuild integration targets 2022, so
  the runner is pinned rather than `windows-latest`.
- the Vulkan SDK comes from LunarG's own installer, not a trimmed install.
  ggml's Vulkan backend asks for SPIRV-Headers' CMake config, which trimmed
  installs leave out. that's what failed yuey's first release dry run.
- the same ggml fork everywhere (`betweentwomidnights/ggml`), pinned as a
  submodule. each service still ships its own copy of the ggml DLLs in its own
  folder. A multi-service repo such as sa3.cpp shares its complete bundle among
  its own consumers; independent projects keep separate ggml copies. The CUDA
  runtime is shared across projects.
- the Visual C++ runtime in core, beside the executables, copied from the
  redistributable folder of the Visual Studio that built the package. the
  package script fails if it's older than the compiler: binaries from a newer
  toolset can crash on an older `msvcp140`. Windows loads DLLs from an
  executable's own folder before System32, so a service runs on the runtime it
  was built against whatever the machine has, and nobody needs an
  administrator install of the redistributable. it can't be shared the way the
  CUDA runtime is: System32 comes before `PATH`, so a stale system copy would
  win over a shared folder. `BUILD-INFO.json` records its version. the
  runtime and the compiler are read from the build's own CMake
  configuration, and the script runs the staged server's `--props` under a
  DLL-load recorder, failing unless all four DLLs load from the package's
  own folder rather than System32.

the package script runs the tests with the CPU backend loaded dynamically,
exactly as it'll be on a user's machine, before it packages anything. the same
script runs in CI and on a developer machine, so a package built by hand is the
package CI would have built.

## what the executable has to do

gary4local treats the server as a black box with a few promises:

- **`--version`** prints the bare version (`0.2.0`) and exits.
- **`--props`** prints a JSON document to stdout and exits 0, without binding a
  port or loading a model. gary4local runs it right after unpacking, to confirm
  the backend it installed actually came up. the fields it reads:
  - `devices`, a list of `{backend, description, type, memory_total_bytes}`.
    `backend` is ggml's registry name (`CUDA`, `Vulkan`, `Metal`, `CPU`), and
    a GPU backend counts as working only if one of these names it.
  - `hardware.recommended_encoding`, optionally, for services with
    quantization tiers.
- **it's configured by env vars**, so the manifest can stay declarative. at
  minimum: its port, its models folder, and the device, which gary4local fills
  from `${NATIVE_BACKEND}` (`cuda` or `vulkan`).
- **`GET /health`** answers once it's running. that's how gary4local knows the
  service is up.
- **it needs nothing outside its own folder** except the GPU driver and, for
  CUDA, the shared runtime on `PATH`.

the version is written once, in the service's build (`project(VERSION)` in
CMake), and the executable reports that. the package script refuses to
package a release whose tag doesn't match what the built server reports.

## the shared CUDA runtime

`ggml-cuda.dll` needs `cudart64_12.dll`, `cublas64_12.dll` and
`cublasLt64_12.dll`. that's about 550 MB, and it's identical for every service,
so gary4local installs it once, under `native-runtimes/` in runtime storage,
and puts it on `PATH` for any service whose CUDA package asks for it.

it's published from this repo, not from any service:

- `control-center/src-tauri/scripts/package_cuda_runtime.ps1` packages the
  three DLLs, NVIDIA's EULA (as `NVIDIA-CUDA-EULA.txt`) and a
  `RUNTIME-INFO.json`.
- `.github/workflows/cuda-runtime.yml` builds it in CI, dispatched by hand.
  without `publish` it's a dry run that keeps the zip as a workflow artifact.
  with it, the pack becomes release `runtime-cudart-<x.y.z>`, which is never
  marked latest, so gary4local's own release stays the one the releases page
  leads with.

the zip and the tag are named for the exact toolkit (`cudart-12.8.1-windows-x64.zip`
on `runtime-cudart-12.8.1`), so a published pack never changes. the manifest
names it by the compatibility class services ask for (`cudart-12.8`), and a
CUDA package lists that class in `requires`. the workflow refuses to publish
over an existing runtime release.

a new pack is only needed when the services move to a new CUDA toolkit. when
that happens, publish the new pack, pin it, and move the services over in the
same gary4local release.

## the manifest

each native service's entry in `services/manifests/services.json` has
`"runtime": "native"` and a `native` block:

```json
"native": {
  "executable": "yue2-server.exe",
  "version": "v0.2.0",
  "platforms": {
    "windows-x64": {
      "core": {"url": ".../yuey-v0.2.0-windows-x64-core.zip", "sha256": "..."},
      "backends": {
        "cuda": {"url": ".../yuey-v0.2.0-windows-x64-cuda.zip", "sha256": "...", "requires": ["cudart-12.8"]},
        "vulkan": {"url": ".../yuey-v0.2.0-windows-x64-vulkan.zip", "sha256": "..."}
      },
      "prefer": ["cuda", "vulkan"]
    }
  }
}
```

and the shared runtimes sit once at the top level:

```json
"nativeRuntimes": {
  "cudart-12.8": {"url": ".../runtime-cudart-12.8.1/cudart-12.8.1-windows-x64.zip", "sha256": "..."}
}
```

A repo providing several services can define `nativeBundles.<id>` once, with
`version` and `platforms` in the same format. Its service's `native` block
references `"bundle": "sa3"` and supplies `executable`, optional `args` and
`env` overrides. Resolution rejects unsafe/unknown identities and contradictory
consumer pins. The bundle installs once at `services/<bundle>/native`; consumers
share its backend and version. A Python service may have a native candidate
without setting `runtime` to `native`, for preparation before migration.

a `sha256` of `"unpublished"` means nothing has been pinned yet. gary4local
refuses to install it and says why, rather than downloading something it can't
check.

`prefer` is the service's own order for automatic backend choice. yuey prefers
CUDA on NVIDIA even though Vulkan also runs there, because gary4juce lives
inside a DAW and Vulkan has stalled beside one. each service gets measured for
its own order.

pins are written by a script, never by hand:

```bash
node control-center/src-tauri/scripts/pin_native_release.mjs --service yuey --repo betweentwomidnights/yuey.cpp --tag v0.2.3
node control-center/src-tauri/scripts/pin_native_release.mjs --runtime cudart-12.8 --repo betweentwomidnights/gary-localhost-installer --tag runtime-cudart-12.8.1
node control-center/src-tauri/scripts/pin_native_release.mjs --bundle sa3 --repo betweentwomidnights/sa3.cpp --tag v0.1.3
```

These read the release's `SHA256SUMS` and edit only the selected definition in
place. Service/bundle pins also update their version. A service that references
a bundle must be pinned using `--bundle`. `--sums` and `--manifest` allow offline
fixture checks; run `node --test control-center/src-tauri/scripts/pin_native_release.test.mjs`.

## how gary4local installs a runtime

"install runtime" does this:

1. **detects the GPU** and lists the backends the machine can run, in the
   service's `prefer` order. a backend picked in the service's panel is the
   only candidate, so if it fails, the install fails loudly. there's no CPU
   runtime: these models take minutes per song on a GPU, so on a CPU they'd
   only look broken, and a machine without a supported GPU is told so.
2. **downloads core**, resuming a partial download and keeping it only if its
   SHA-256 matches.
3. **for each candidate backend**: downloads its zip and any shared runtime it
   `requires` (installed once; a runtime already there with the pinned hash is
   kept), unpacks core plus the backend into a staging folder, and runs
   `--props` with the runtime on `PATH`. the first backend that reports its
   devices wins. if the automatic choice doesn't come up, the next one is tried,
   and the panel says so instead of quietly running somewhere else.
4. **swaps the successfully probed staging folder into `services/<id>/native`**
   (or `services/<bundle>/native`), keeping the old
   install until the new one is in place, and writes `gary-native.json` (the
   version, the backend it ended up on, the one that was asked for, and any
   fallback reason) and the `--props` output beside the executable.

an installed runtime whose `gary-native.json` version differs from the
manifest's shows "update runtime". the executable and its DLLs are locked while
the service runs, so a rebuild refuses to start until every consumer is stopped
and its registered trainer/converter jobs have exited. Installers serialize
shared package mutations. Storage maintenance counts a bundle once and protects
the shared CUDA pack while even a prepared bundle requires it.

the binaries aren't code-signed. downloads made by gary4local itself carry no
Mark of the Web, so SmartScreen doesn't apply, but Smart App Control can still
block the executable. when it does, gary4local's error explains how to get past
it. an executable Windows can't load at all, because a DLL it imports is
missing or outdated, gets an error that says so and asks for a reinstall,
instead of a bare status code.

## testing before a release exists

two overrides, both read from gary4local's environment at launch:

- **`GARY4LOCAL_NATIVE_PACKAGE_DIR`** points at a folder of packages with its
  own `SHA256SUMS`, such as a service repo's `dist\`. the whole install flow
  runs against it: same selection, same checks, hashes from that folder. a
  runtime pack built locally is named for the local toolkit
  (`cudart-12.8.0-...`), so for a runtime, the one pack in the folder named for
  its class (`cudart-12.8`) stands in for the pinned file. build one with a
  service's `package-windows.ps1 -CudaRuntime`, or with this repo's
  `package_cuda_runtime.ps1`.
- **`GARY4LOCAL_NATIVE_DIR_<ID>`** (for yuey, `GARY4LOCAL_NATIVE_DIR_YUEY`)
  points straight at a build folder, such as `C:\dev\yue2.cpp\build-cuda\bin\Release`.
  nothing is installed; gary4local just runs that executable.
  `GARY4LOCAL_NATIVE_BACKEND_<ID>` picks the device, and defaults to auto.

The Windows darius CUDA smoke test uses the desktop installer to check that
the engine can load the shared CUDA runtime. Set
`GARY4LOCAL_ACTIVE_RUNTIME_ROOT` to an isolated directory with the darius
manifest at `services/manifests/services.json` and
`{"nativeBackends":{"darius":"cuda"}}` in `app_settings.json`. Set
`GARY4LOCAL_NATIVE_PACKAGE_DIR` to the folder with the darius core and CUDA
archives, the matching shared CUDA archive, and their `SHA256SUMS` entries.
Run the opt-in test from the installer checkout.

```sh
cargo test --manifest-path control-center/src-tauri/Cargo.toml --lib installs_darius_cuda_with_the_shared_runtime -- --ignored --nocapture
```

## releasing, end to end

1. **the service.** cut and publish its release by its own checklist (yuey's is
   in [packaging](https://github.com/betweentwomidnights/yuey.cpp/blob/main/docs/packaging.md)),
   including a CI dry run before anything is public.
2. **the CUDA runtime**, only when it changes: dispatch `cuda-runtime.yml` as a
   dry run, then again with `publish`.
3. **pin** the new release (and runtime, if it changed) with
   `pin_native_release.mjs`.
4. **test the published path** with no override set, on CUDA and on Vulkan:
   install, start, and run the service from gary4juce. this is the first time
   gary4local downloads from the real URLs, so don't skip it.
5. **ship gary4local** with the pin, by [the release guide](releasing.md).

once gary4local pins a release, its assets don't change. a fix is a new patch
version, never a new file under an old tag. the one exception is rerunning a
service's workflow to attach assets that are missing, before anything has
pinned the release.

darius pins like any other service now that it is in the bundled manifest.
the script rewrites its Windows, Linux and macOS archives from the release's
`SHA256SUMS`, `SHA256SUMS-linux-x64`, `SHA256SUMS-linux-arm64` and
`SHA256SUMS-macos`. the macOS archive is Apple Silicon only and needs macOS 14.
the Windows standalone archive is a separate download and isn't pinned.

```sh
node control-center/src-tauri/scripts/pin_native_release.mjs --service darius --repo betweentwomidnights/mrt.cpp --tag v0.3.0
```

## bringing another service over

for sa3.cpp, audiocraft.cpp and acestep.cpp:

1. copy yuey's `ci/package-windows.ps1` and `.github/workflows/release.yml`,
   rename the service and its executables, and keep everything else, including
   the checks and the Visual C++ runtime in core. differences should be deliberate and written down here.
2. make the server keep the promises in [what the executable has to do](#what-the-executable-has-to-do).
3. add a `THIRD_PARTY_NOTICES.md` for whatever else the service vendors.
4. add its manifest entry with `"sha256": "unpublished"`, test it through
   `GARY4LOCAL_NATIVE_PACKAGE_DIR`, then release and pin as above.

### replacing a python service

the rule that matters most: a working Python setup is never removed as a side
effect of anything, not an update, not installing a native runtime, not
switching engines. people have working sa3, jerry, foundation, carey, gary and
terry setups, and the worst outcome of a migration is losing one of those and
then hitting a problem with the native one. so the native runtime installs
beside the Python env, the switch is checked before it's made, cleanup is a
separate step the user starts and reviews, and user data (LoRAs, training runs
and checkpoints, prompt pools, captions, outputs) is never on a cleanup list.
a LoRA that needs another format for the native runtime is converted as a copy.

a service that already ships as python (sa3, foundation-1, stable-audio,
carey, gary, terry) keeps `"runtime": "python"` in the manifest. users move to
native one profile at a time, so its entry gets a `migration` block beside
`native`. the shared engine (`migration_inventory.rs`, `migration_cleanup.rs`,
`migration_code.rs`) reads that block and does the rest:

```json
"migration": {
  "dataDir": "sa3",
  "label": "SA3",
  "dataLabel": "LoRAs, prompts, training jobs and checkpoints",
  "legacy": {
    "envDirs": ["env", ".venv"],
    "hfRepos": [
      {"repo": "stabilityai/stable-audio-3-medium", "label": "PyTorch inference weights"},
      {"repo": "stabilityai/stable-audio-3-medium-base", "label": "PyTorch training base", "role": "training-base"}
    ],
    "staged": {"dir": "sa3/training/models/sa3-medium/base", "label": "staged PyTorch training base",
               "role": "training-base", "files": ["model_config.json", "..."]},
    "code": {"files": ["api.py", "..."], "packages": ["stable_audio_3", "..."]}
  }
}
```

- **`dataDir`** is the service's user-data folder. its native selection, the
  profile's record of the switch, is `<dataDir>/native-runtime.json`, and
  cleanup never removes anything inside it except `legacy.staged` files.
- **`legacy`** is everything cleanup may ever remove. nothing outside it is a
  candidate, and each candidate must still resolve exactly where the block
  says, without overlapping user data, native files, another service's folder
  or another model in the hub. code is removed only where it still matches
  the inventory recorded when the bundle was installed.
- **`role`** tags a legacy artifact that has a native replacement, so the
  service can refuse cleanup until the replacement exists.
- **`native.modelsDir`** (on the `native` block, since a native-only service
  like yuey has one too) is the runtime's folder under the profile's models
  directory. cleanup never touches it, and moving storage carries it, along
  with every migrating service's `dataDir` and its selection, which is copied
  last so an interrupted move never looks migrated.

what the block can't say, the service implements as `migration::Service`:
its selection's encoding check, user data its own records point at (sa3's
LoRA catalogs, training datasets, decoder correction), any cleanup blocker,
and for storage moves, which records must parse to be carried and which
files its records hash and so must be copied byte for byte. once native, it
also says which of its jobs block a start, what else must be on disk before
it starts, how the selected tier changes its launch arguments, and whether a
client adapter keeps the python-era contract on the public port (sa3's does,
while its server listens on `SA3_PORT`).

proving the runtime before the switch is the service's own `verify_native`,
built from shared pieces: `NativeLaunch` for the exact process the service
will run, and `migration_verify::PrivateServer`, which starts it on a private
port, waits for `/health` with every required capability, and kills it when
dropped. sa3 adds its offline probes, model hashes, adapter checks, a
generation smoke test and a two-step training run on top. the proof only
runs for a real migration, while a Python environment or legacy weights are on
disk (`migration::proof_needed`). a fresh install has nothing to fall back to,
so it records an unproved selection and starts; its downloads were already
hash-checked, and the runtime releases' CI runs the functional checks. a service with a block and no implementation still gets the shared
inventory and cleanup; `sa3_migration::Sa3` is the reference.

## macOS packages

AudioCraft, SA3, ACE-Step and Yuey publish universal archives with both the core and
Metal plugin. The `macos-arm64` manifest lists the same verified archive as
the core and Metal backend. The desktop installer downloads and unpacks it
once. `pin_native_release.mjs` reads `SHA256SUMS-macos` for these archives.
Apple Silicon is the supported desktop target.

## not yet

- **native code for older NVIDIA cards.** the CUDA build carries native code
  for RTX 30, 40 and 50 cards. older ones (RTX 20, GTX 10) run through code
  the driver compiles on first use, which needs a driver new enough for CUDA
  12.8 and makes the first run slow; if CUDA won't come up, they fall back to
  Vulkan. adding their native code costs build time and package size, so it
  waits until someone on one of those cards asks.
- **code signing.** see above. it would take a certificate, and the Smart App
  Control workaround is the price of not having one.
