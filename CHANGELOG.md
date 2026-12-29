# changelog

this is where we're keeping the version history that used to live at the top
of the main README. the README should stay focused on what gary4local is now;
this file gets to remember how we got here.

## v0.10.0 - 2026-12-29

darius plays your midi now, and scores can change meter.

[magenta realtime 2](https://github.com/magenta/magenta-realtime) joins MRT3 in
the darius row. MRT3 listens to a recording and accompanies it. MRT2 plays the
notes you give it, in the styles you describe, and gary4juce v5.3.0's new
**MRT2** sub-tab sends it midi. it runs on the same port, 8008, through
[mrt.cpp v0.6.0](https://github.com/betweentwomidnights/mrt.cpp/releases/tag/v0.6.0).

**models** has three versions of it: base Q4_K_M (1.7 GB), base Q8_0 (2.7 GB) and
small Q8_0 (0.3 GB). they share about 0.8 GB of files with MRT3, and either one
works without the other. so far we've only used MRT2 in gary4local on Windows.

MRT2 can also play along with a recording. it mostly ignores the harmony of
audio you hand it but follows notes closely, so darius writes out the melody and
chords first. **add audio tools** in the darius panel gets what that takes:
yuey's runtime and the SheetSage2 model, minus anything you already have. you
don't have to set up or start yuey.

if you'd rather play MRT2 live,
[MRT2Keys](https://github.com/betweentwomidnights/mrt.cpp/releases/tag/mrtiplug2-v0.8.0)
is a VST3 and standalone app that runs it as an instrument. the darius panel
links to it beside MRTIPlug2. it brings its own runtime, and can use the models
you've already downloaded for darius.

yuey and ACE Music can rephrase a score in another meter, from gary4juce's score
window. yuey does 4/4 and 6/8, and ACE Music does 7/8 as well.
[acemusic.cpp v0.1.15](https://github.com/betweentwomidnights/acemusic.cpp/releases/tag/v0.1.15)
also recognizes a song in seven that got transcribed in 3/4 or 4/4, which is how
they arrive, since SheetSage2 never writes 7/8. how well ACE Music stays in seven
depends on the transcription, so try another seed if one drifts.

transcriptions keep their beat. SheetSage2 sometimes lost or repeated one, which
left a stray short bar in a 4/4 song and put every later note a beat off the
recording. it happened in 11 of the 19 recordings we tried.
[yuey v0.3.14](https://github.com/betweentwomidnights/yuey.cpp/releases/tag/v0.3.14)
puts that beat back, for ACE Music and darius too.

on a laptop with two GPUs, darius picks the discrete one on Vulkan now.

gary and terry move to
[audiocraft.cpp v0.1.8](https://github.com/betweentwomidnights/audiocraft.cpp/releases/tag/v0.1.8)
and carey to
[acestep.cpp v0.1.10](https://github.com/betweentwomidnights/acestep.cpp/releases/tag/v0.1.10).
both only pick up a newer ggml, so they should sound and run about the same.

every row but jerry, SA3 and foundation-1 shows **update runtime** until you
install its new one. update yuey even if you only use ACE Music, since it does
the transcribing.

on a mac, updating from the mounted disk image or another read-only place now
tells you to move gary4local to Applications first, instead of failing partway.
**add lora** in the yuey row links
[a LoRA](https://huggingface.co/monsterovich/yue2-keygen-music-lora) you can try
it with, and says which file goes where.

headless gary is v0.7.0, with the same runtimes. set a darius profile's `model`
to `mrt2-base` or `mrt2-small` to run MRT2. it can't install darius's audio tools
yet, so MRT2 there takes midi only. `gary update` installs it.

compatible with gary4juce v5.3.0.

## v0.9.1 - 2026-12-24

a hotfix for ACE Music on older macs, with two new choices for yuey's audio
continuations.

ACE Music's runtime couldn't load on macOS 13 or 14. acemusic.cpp's mac package
was built without a deployment target, so it took the build machine's macOS 15
as its minimum, even though gary4local supports 13.3 and newer.
[acemusic.cpp v0.1.12](https://github.com/betweentwomidnights/acemusic.cpp/releases/tag/v0.1.12)
is built for 13.3, and its packaging now refuses a build that needs anything
newer. we checked that in the package itself, but haven't run it on a mac that
old yet. if ACE Music wouldn't start on your mac, press **update runtime** in its
row. our other mac runtimes were already built for the right version. darius
still needs macOS 14.

yuey's generation panel has a new **audio tokenizer** choice, which is how yuey
hears a recording when it continues the audio itself. mothersuperior v9 stays the
default. the new one is
[WannabeTokenizer V3](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer)
by ManyOtherFunctions, and in our tests it stayed closer to the recording. they
write different music from the same clip, so it's worth trying both. **download
wannabe v3** gets it from its author's page (1.7 GB) and converts it on your
computer, which leaves an 850 MB file. we don't host it ourselves because that
page doesn't state a license of its own.

**keep my recording**, in the same panel, puts your own audio back over the start
of an audio continuation and renders the new music from it. it's off by default,
so a continuation still opens with yuey's version of your recording unless you
turn it on. gary4juce doesn't need an update for either one.

yuey also unloads its models after every job now, even if a request asks to keep
them. the services share one GPU, and yuey could otherwise leave 3.5 GB sitting
in VRAM beside the next one.

both yuey settings need
[yuey v0.3.11](https://github.com/betweentwomidnights/yuey.cpp/releases/tag/v0.3.11).
SA3, stable audio and foundation-1 move to
[sa3.cpp v0.2.9](https://github.com/betweentwomidnights/sa3.cpp/releases/tag/v0.2.9),
which checks a LoRA file's header before converting it, so a broken or malicious
file gets an error instead of crashing the server. all three runtimes are on ggml
v1.2.0 now. each one shows **update runtime** until you install it.

headless gary is v0.6.1, with the same runtime versions and the same yuey
unloading. `gary update` installs it.

compatible with gary4juce v5.2.0.

## v0.9.0 - 2026-12-22

ACE Music joins the carey family. it runs [ACE Music](https://acemusic.ai) v1
Flash through `acemusic-server` from
[acemusic.cpp](https://github.com/betweentwomidnights/acemusic.cpp), our GGML
port, pinned to
[v0.1.11](https://github.com/betweentwomidnights/acemusic.cpp/releases/tag/v0.1.11).
it listens on port 8009 beside ACE-Step, which keeps the `carey` service and
port 8003, and each has its own runtime, models and start button. Windows gets
CUDA or Vulkan with the same runtime picker as the other services, Apple Silicon
gets Metal, and Linux x64 and arm64 get Vulkan.

from gary4juce it creates songs with or without lyrics, remixes a recording or
your own midi, and continues audio. it can write a score before it renders, or
follow one you give it, and hands that score back as midi.

**models** in the ACE Music row downloads one 8.9 GB bundle. that's enough for
create, and for remixing midi. remixing or continuing a recording also needs the
audio tools: yuey's transcriber and VAE encoder, plus two encoders converted from
[HoppouAI](https://huggingface.co/HoppouAI)'s. **add audio tools** in the ACE
Music panel fetches whatever you're missing, up to 3.5 GB plus yuey's runtime,
and offers to restart ACE Music, since it picks the tools up at launch. you don't
have to set up yuey or run it. its row says so when only these tools are
installed, and removing them later leaves yuey alone if you do use it.

continuing from audio keeps up to 240 seconds of the source, and nothing needs
FFmpeg.

**natural length, seconds** in the ACE Music panel is how long a song can get
when you **let ACE Music choose**, from 120 to 600 seconds. it defaults to 120,
it's read when ACE Music starts, and on continue it includes the source.

on CUDA the language model replays recorded CUDA graphs, which is a little
faster. start gary4local with `ACEMUSIC_LM_CUDA_REPLAY=0` to turn that off.
the renderer uses mixed precision, and `ACEMUSIC_DIT_PRECISION=f32` puts full
precision back, a bit slower.

refreshing gary4local's bundled resources no longer drops standalone runtimes
you already installed, darius's included.

headless gary is v0.6.0 and runs ACE Music too. `gary audio-tools acemusic`
installs the audio tools, and `gary doctor` says whether transcription and audio
continuation are ready. three headless installer fixes came out of testing the
published packages:

- `install` fetches the shared CUDA runtime when a package needs it, so Windows
  CUDA packages work for every service.
- yuey's CUDA package was refused because its build info doesn't list the tests
  it ran. packages pinned in our own manifest may leave that out now.
- long Windows runtime folders are shortened before their CPU backends pass 250
  characters. past that, ggml skipped them without saying anything. a profile
  with a long path might need `install` again.

`gary update` installs it.

compatible with gary4juce v5.2.0.

## v0.8.0 - 2026-12-15

darius is back, as a native service this time. it runs
[magenta realtime 3](https://github.com/magenta/magenta-realtime) through
`darius-server` from [mrt.cpp](https://github.com/betweentwomidnights/mrt.cpp),
our GGML port of MRT3, pinned to
[v0.4.0](https://github.com/betweentwomidnights/mrt.cpp/releases/tag/v0.4.0). it
listens on port 8008 beside the other services, on Windows (CUDA or Vulkan),
Linux x64 and arm64 (Vulkan) and Apple Silicon (Metal). the CUDA backend uses
the same shared CUDA runtime as everything else, so an NVIDIA machine that
already has it downloads only darius's own backend.

**models** in the darius row installs SpectroStream (the codec), MusicCoCa (the
style encoder, which comes as TFLite files and a tokenizer) and the Q4_K_M or
Q8_0 transformer, each checked against its pinned hash like any other model.

**longest render, seconds** in the darius panel caps how much of a long source
a render accompanies, from 10 to 600 seconds. it defaults to 600, darius's own
ceiling, so nothing is cut short unless you ask. it's read when darius starts,
so saving it restarts darius if it's running. gary4juce says so when a render
was capped.

mrt.cpp v0.4.0 makes the live tick about a third faster on CUDA and about 9%
faster on Vulkan than the v0.3.0 we tested darius with: the frame and codec graphs are built once instead of every tick, and
the codec's upsampling layers no longer multiply zeros. the details and numbers
are in mrt.cpp's
[benchmarks](https://github.com/betweentwomidnights/mrt.cpp/blob/main/docs/BENCHMARKS.md).

the darius panel also links the
[MRTIPlug2 0.6.0](https://github.com/betweentwomidnights/mrt.cpp/releases/tag/mrtiplug2-v0.6.0)
release. MRTIPlug2Demo is a VST3 and standalone app that jams along with your
input in real time through this darius, on port 8008, with no setup.

the only mac we've tested on is a fanless M4 MacBook Air. renders work there,
at about 1.3 times the length of the audio, but live jamming can't keep up yet:
a 40 ms block takes about 85 ms. that matches upstream MRT3, whose
[hardware table](https://github.com/magenta/magenta-realtime#hardware-requirements)
wants a Pro or Max chip for real time. we haven't been able to try a Pro or Max.

native runtime folders are named by hashing their package checksums when the
full name would push an executable past Windows' 260-character path limit, so a
deep install folder no longer breaks a runtime. it applies to every native
service.

three smaller fixes, all found while testing darius on the M4:

- a developer build pointed to by `GARY4LOCAL_NATIVE_DIR_<ID>` no longer shows
  "runtime package pending" on its card.
- the install stamp records the hashes the archives were actually checked
  against, which matters when a test install uses `GARY4LOCAL_NATIVE_PACKAGE_DIR`.
- a model download refused because another one was running stops saying so once
  nothing is downloading.

headless gary is v0.5.0 and runs darius too. `gary update` installs it.

compatible with gary4juce v5.1.0.

## v0.7.10 - 2026-12-03

you can share your own SA3 LoRAs with the registry now. every LoRA you trained
or added yourself has a **share** button in the SA3 LoRA manager; ones you
installed from the registry don't. it opens a form for the registry name people
will install it as, and optionally a title, a description, a trigger word, how
you'd like to be credited, and up to four links to the artists it learned from
or your own page. its dice prompts go with it. **share for review** uploads the
LoRA as sa3.cpp prepared it, so prepare it first if it isn't.

a person listens to every upload before it's listed, so nothing goes public
straight from the form. the manager keeps a **shared with the registry** list
that says where each upload stands: waiting for review, listed (with the name
and version it went in under), or declined, with the reviewer's reason. it
checks for news each time the manager opens. **withdraw** takes back an upload
that's still waiting, and **dismiss** clears a finished one from the list. a
declined LoRA can be shared again.

leave **credited as** blank and the upload is anonymous: it carries only what
you typed in the form, the reviewer is told about it without any trace of who
sent it, and the intake keeps no request logs. gary4local keeps a private token
for each upload, which is how it checks the status and withdraws it, and that
token never leaves your computer except to ask about that upload.

two limits. the registry takes LoRAs up to 512 MB; a bigger one says so instead
of uploading. and the intake forgets an upload 30 days after it's sent, so a
LoRA still waiting then keeps the last status the app saw.

link addresses have to start with `https://` and can't contain spaces or most
punctuation, `&` included. YouTube's share links add an `&si=` tracker, so
gary4local drops it, and a link that still breaks the rules says which address
is wrong and why.

runtimes don't change, and neither does headless gary, which stays at v0.4.1.

compatible with gary4juce v5.0.9.

## v0.7.9 - 2026-12-03

SA3 LoRAs come from a registry now. **browse the registry** in the SA3 LoRA
manager opens a page of LoRAs ready for the plugin's dice: kev, keygen, koan
and succession to start, each with a description, its trigger word, a few of
its dice prompts, and links to the artists it learned from. **install**
downloads one, checks it, prepares it for sa3.cpp and adds it to your LoRAs
with its prompts, so the plugin's dice work as soon as you refresh its LoRA
menu. when a newer version is published, the card says **update**, and
updating keeps the strength you set. registry LoRAs install for SA3's C++
runtime, and SA3 has to be stopped while one installs, the same as adding a
LoRA from a file. the page fetches a fresh copy of the registry every time it
opens, so a LoRA published while gary4local is running shows up without a
restart.

the registry is a static index at loras.thecollabagepatch.com, signed with a
key whose public half is built into gary4local. the app uses an index only
after its signature checks out, refuses one older than the newest it has seen,
and keeps a download only if it matches the size and SHA-256 the index signed.
a LoRA can be taken down. it then disappears from the page, and anyone who
installed it is told so, but their copy is never deleted. every card has a
**request takedown** link that shows where to email and what to put in the
subject, with buttons to copy each.

"needs preparing" no longer appears after a runtime update. sa3.cpp and yuey's
converters change with each release, so every LoRA an older converter had
prepared got that label, though each one still loaded and played fine.
installing an SA3 or yuey runtime now re-prepares those LoRAs itself while the
service is stopped, and the list counts them as ready. if a re-preparation
fails, the LoRA keeps the copy that worked. SA3's runtime is shared with
stable-audio and foundation, so this happens whichever of the three the update
came in under.

runtimes don't change, and neither does headless gary, which stays at v0.4.1.

compatible with gary4juce v5.0.9.

## v0.7.8 - 2026-12-01

yuey trains LoRAs in Control Center. **train lora** in the yuey row opens a
trainer laid out like SA3's. pick a folder of WAV or FLAC recordings and write
each one's caption in **edit prompts**, the same editor SA3 uses, or let
**auto-label all** caption every recording with carey's native ACE-Step
captioner. a caption needs genre tags, a tempo and a major or minor key, and
train stays disabled until every caption has them. a recording can have lyrics
beside it, and recordings with lyrics train as vocal music. **train on full
tracks** teaches the planner each recording from its start, up to a length you
set. it's off by default because each update takes several times longer and
needs more GPU memory; the dialog estimates it from yuey's measured table,
about 5.5 GiB for a four-minute song on CUDA. a recording shorter than the
training window is skipped and listed in the dataset review, or, with full
tracks on, trains the planner only. every style trains on the base model, and
the plugin's instrumental toggle applies yuey's instrumental adapter when you
generate. learning rates are written like `2e-5`, as in SA3 and carey. runs
keep their history and live logs, stop and continue from their last
checkpoint, and **delete run data** removes a run's prepared data, checkpoints
and logs while any style it published stays. the dialog carries a yellow
notice, because it's true: we're not happy yet with any LoRA we've trained for
this model, and SA3 or ACE-Step may be more fun to train first.

training works on macOS too, on Metal, from yuey v0.3.8. it's slow for now: an
M4 MacBook Air takes about 29 seconds per planner update on 30-second windows,
about 13 times a DGX Spark, and peaks around 3 GB. speeding up Metal training
is ggml work for another day. stop and continue also work properly on Linux and
macOS now. the training worker had inherited the server's registry lock, so
every stop and resume there answered "Training registry is busy".

**add lora** in the yuey row brings in LoRAs trained elsewhere. a pair of PEFT
safetensors, one for the semantic planner and one for the acoustic decoder, or
one file covering both, is converted by yuey's runtime with each part's
strength baked in, so keygen's suggested 0.8 and 0.5 come along and the
plugin's one strength slider scales the whole style. a yuey GGUF someone
trained already is installed as it is. the list shows every style: an import
can change its strengths, which converts it again from its sources, and a style
trained here can have its dice prompts edited or be deleted along with its run.
the popup links the keygen LoRA on Hugging Face as an example pair and says
which file goes where.

runtimes move to yuey v0.3.8, sa3.cpp v0.2.7, audiocraft.cpp v0.1.6 and
acestep.cpp v0.1.8. sa3.cpp v0.2.7 conditions on whole seconds, the way Stable
Audio 3 trains. a duration that wasn't whole seconds, like 1.5 s with
small-sfx, gave steady noise that never went quiet, and now renders cleanly;
whole-second durations are byte for byte what they were. thanks to the report
in sa3.cpp#108. sa3.cpp also gains per-LoRA layer filters and denoising
intervals in its API. audiocraft.cpp and acestep.cpp only move to the same
ggml, with nothing changed at runtime.

headless gary is v0.4.1, with the same runtimes. its LAN listener refuses
yuey's training endpoints: training starts from Control Center on the machine
itself. `gary update` installs it.

compatible with gary4juce v5.0.9.

## v0.7.7 - 2026-11-25

headless gary can be reached from another computer now. `listen on` in the
console starts an opt-in LAN listener on port 8020 and prints the two things
gary4juce asks for in gary settings > gary4local host: the machine's address
and a pairing token. every request needs that token; without it the listener
answers 401, so other machines on the network can't use your GPU just by
finding the port. the token is shown once. `listen rotate` makes a new one and
the old one stops working. there's no TLS, so keep it to networks you trust.
gary4juce v5.0.8 is the first version that can pair, and it shows `paired`
while the listener answers but no service is running yet, instead of
`disconnected`. more in the
[headless guide](control-center/runtime-core/README.md#the-lan-listener).

headless gary updates itself. `gary update` (or `update` in the console) reads
its own signed feed, shows the new version and its notes, and installs only
after you say yes. it checks the archive's SHA-256 and its signature against
the same key the desktop app trusts, installs it beside the old version, and
switches over in one step, so `gary update --rollback` can go back. the
console checks once when it opens; `GARY4LOCAL_HEADLESS_UPDATE_CHECK=0` turns
that off. headless gary is v0.4.0 in this release, and its version is separate
from the desktop app's. archives from v0.7.6 and earlier can't update
themselves, so those take a one-time `install-gary.sh --replace` with the new
archive. after that, `gary update` handles it.

headless and desktop share models. headless used to keep its own copy of every
model, so a machine running both held them twice. the standard headless
profiles now use desktop's models folder, follow desktop's storage setting the
way the LoRA library already did, and use desktop's default location on a
machine without desktop. an existing headless install merges its models into
that folder once: identical copies are removed, and a copy that differs from
the catalog's is set aside under `models-unmerged` instead of deleted. removing
a model removes it for both apps, and the console says so. downloads lock each
file, so the two apps wait for each other instead of writing the same file.

installing a jerry finetune in headless gary now downloads the base model files
it runs with. a finetune is only its DiT; the text encoder and decoder come
from the base model at the same precision. headless downloaded just the DiT, so
`start stable-audio` with jerry-grunge waited out a 30 second health check and
then only said it timed out. a service that reports missing model files now
stops the start straight away and says which file is missing.

yuey keeps continuations to its natural length ceiling as a whole. the ceiling
used to cover only the bars a continuation added, so continuing an output that
was already a couple of minutes long kept every source bar, took around ten
minutes, and sounded worse the further it ran past where the song wanted to
end. now the source plus the new bars has to fit, with at least 10 seconds
left for new music, and a source that's too long is refused straight away. a
remix source longer than the ceiling is refused the same way. gary4juce v5.0.8
checks the length before uploading. the ceiling is still the natural length
setting in yuey's panel, 96 seconds by default, and headless yuey now uses the
same default instead of the server's own 180.

adding a carey LoRA reads its model family from the adapter's own weights, so
XL adapters from the retired gary4local for Mac load without picking XL by
hand. before, the add LoRA modal guessed from the folder name and sent that
guess, and an XL run in a folder without "xl" in its path failed to load.

the runtime pins move to sa3.cpp v0.2.6, acestep.cpp v0.1.7 and yuey.cpp
v0.3.4. all three run their Windows tools with UTF-8 as the process code page,
so models, LoRAs and audio under a Windows user folder with non-ASCII
characters in its name load. sa3.cpp also converts LoRAs trained in the retired
gary4local for Mac and keeps their adapter config in the converted file.
audiocraft.cpp stays at v0.1.5.

compatible with gary4juce v5.0.8.

## v0.7.6 - 2026-11-23

gary4local runs on Apple Silicon Macs. it's the same app as on Windows and
Linux, with the same name and identity, and it replaces
[gary-localhost-installer-mac](https://github.com/betweentwomidnights/gary-localhost-installer-mac)
and its Python services. it needs an M-series Mac on macOS 13.3 or newer. the
disk image is signed with our Developer ID and notarized by Apple, so it opens
from Applications without a Gatekeeper warning. Intel Macs and the headless
console on macOS haven't been validated.

every service runs on the C++ runtimes with Metal: gary and melodyflow from
audiocraft.cpp, jerry, SA3 and foundation-1 from sa3.cpp, carey from
acestep.cpp, and yuey from yuey.cpp. `set up all runtimes` installs the
published Metal packages, and models download from each service's Models panel,
the same as on Windows. there's no migration from gary4local-mac: the C++
runtimes use their own model files, so models download again.

the Metal runtimes ship precompiled shader libraries. before, the Metal backend
embedded its shader source and compiled it again every time a service started,
and on an M4 MacBook Air that compile was most of a cold start. each package
now carries `default.metallib`, a BF16 variant for macOS 14 and newer, and the
tensor library for newer GPUs, and loads them from beside the backend.

the Mac app updates itself like the Linux one, from the preview update
channel: it offers `install update`, replaces itself in Applications and
restarts. v0.7.6 is the first Mac release, so the first in-app update you'll
see is the next one.

pressing `start` on a fresh native setup launches the service right away, on
every platform. before, start ran a private test server first: it rehashed the
model files and ran test generations, which for carey meant a generation, a
continuation and a lego stem before it would accept a single request. that was
tolerable on NVIDIA and painfully slow on a MacBook Air. downloads are already
hash-checked as they arrive and the runtimes are tested in CI, so a fresh
install doesn't need it. migrating an existing Python installation still proves
the C++ runtime with test generations before switching, because that's when the
old installation gets cleaned up.

app updates no longer delete the shared runtime folders. gary and melodyflow
share the audiocraft runtime, and jerry, SA3 and foundation-1 share the sa3
runtime. the first launch after an update could remove those folders, and the
services would need their runtime set up again.

the runtime pins move to sa3.cpp v0.2.5, audiocraft.cpp v0.1.5, yuey.cpp
v0.3.2 and acestep.cpp v0.1.6. on Windows and Linux the only behavior change is
jerry's: the decoder now works on just the latent frames the requested audio
depends on, instead of the whole 256-frame canvas, so a four-second render
decodes 96 frames. the output is bit-identical to v0.2.4 in our Windows CUDA
tests. the other packages only changed on macOS. the Windows app and tray icon
also match the new Mac Dock artwork now.

Windows passed a generation regression test in the DAW with a production
installer build. the signed Mac build passed install, runtime setup, a fresh
start, and generation with gary, melodyflow, yuey, carey, jerry and SA3 on an
M4 MacBook Air. Linux passed
CI, without a hands-on test this round.

compatible with gary4juce v5.0.7, and with gary4juce v5.0.7-linux-preview.1 on
Linux. on macOS, use v5.0.7 or newer: the older Mac builds of gary4juce were
made for gary4local-mac.

## v0.7.5 - 2026-11-21

this is a Linux-focused release. Windows desktop users can skip this one;
generation and native runtime versions are unchanged from v0.7.4.

gary4local can run from a Linux terminal now, without the desktop app or a
display. the release includes headless archives for x64 PCs and arm64 machines
such as the DGX Spark. extract one somewhere you want to keep it, run
`install-gary.sh`, and type `gary`. the installer adds a launcher in
`~/.local/bin`; the extracted binaries stay where you put them. the
[headless guide](control-center/runtime-core/README.md) covers installation,
updates and storage.

the console manages all seven services, with arrow-key pickers for models and
precision, GPU-based recommendations where available, model downloads and
removal, logs, and `start all` / `stop all`. it uses the same default client
ports as desktop. generation still comes from a client such as gary4juce or
the service's HTTP API. explicit commands also have a noninteractive JSON
interface for agents; guided training is in the human console for now.

SA3 and carey can import and train LoRAs from the console. the training flow
walks through a dataset, auto-labeling and sidecar review before the trainer
settings, and reports pre-encoding progress rather than sitting silently on
step zero. `cancel` requests a checkpoint-safe stop. completed runs register
their adapter and dice prompts; `loras` lets you select an earlier inference
checkpoint without changing the adapter's name.

new standard SA3 and carey profiles share desktop's LoRA library: adapters,
checkpoint choices, training history and dice prompts. runtime packages,
model weights and service settings remain separate. existing experimental
headless profiles stay isolated until you explicitly run `share-loras`;
that migration backs up the config and retains the original files. a
per-service process lock coordinates desktop and terminal access to a shared
library, including training, registry edits and storage moves. stop a service
in one interface before using its library from another.

Linux generation uses Vulkan; a CPU-only machine isn't a target. headless
service startup and LoRA training were tested on the DGX Spark, and Linux x64
builds are checked by CI but still need hands-on testing. listeners stay on
loopback: connecting a DAW on another machine currently needs SSH port
forwarding. a remote URL setting in gary4juce and macOS/Metal packaging are
still follow-up work. Windows desktop passed the automated checks and a
manual generation regression test. runtime pins haven't changed from v0.7.4.

compatible with gary4juce v5.0.5, and with gary4juce v5.0.5-linux-preview.1
on Linux.

## v0.7.4 - 2026-11-17

gary4local runs on Linux. there's a `.deb` for amd64 PCs and one for arm64
(DGX Spark), built for Ubuntu 24.04. it's the same app as on Windows, not a
separate preview app: same name, same identity, and its settings, storage
choice and runtime live in the standard `~/.config` and `~/.local/share`
folders. generation runs on Vulkan, on NVIDIA as well as AMD and Intel. a
CPU-only machine isn't a target. the arm64 build was tested end to end on a
DGX Spark with the gary4juce Linux preview; the amd64 build is built and
checked by CI but hasn't been hand-tested on a desktop yet, so treat both as
a preview. the in-app updater works on Linux too. it follows the preview
feed for your architecture and asks for your password once to install the
package, then restarts gary4local. install and launch steps are in
[docs/linux-desktop.md](docs/linux-desktop.md).

runtime releases carry their Linux packages from now on. on Linux,
acestep.cpp v0.1.5 and sa3.cpp v0.2.4 come from the same releases as on
Windows; yuey.cpp v0.3.1 and audiocraft.cpp v0.1.4 predate that, so their
Linux packages still come from their Linux preview releases until their next
version.

on Windows nothing changes in generation, and the runtime pins are the same
as v0.7.3, so there's nothing to fetch with `update all runtimes`. the code
that installs, downloads and checks runtimes moved into a shared crate that
the coming headless server will use as well, and a software Vulkan driver
(llvmpipe, lavapipe, SwiftShader) no longer counts as a GPU when a Vulkan
runtime is installed.

compatible with gary4juce v5.0.5, and with gary4juce v5.0.5-linux-preview.1
on Linux.

## v0.7.3 - 2026-11-16

LoRA training takes tracks longer than ten minutes. carey's trainer refused
any song over 600 seconds with `training audio exceeds the DiT model's
maximum latent duration`. that check ran while the song was being encoded,
before the training window was applied, so setting a shorter window didn't
help. SA3's trainer had the same limit and was quieter about it: it trained
on the first 600 seconds of a longer track and never mentioned the rest.
both limits came over with the reference trainers and most songs are nowhere
near them, which is how they lasted this long. both trainers now encode a
track of any length whole and take each step's crop from anywhere in it. you
don't need to split long files.

the training dialogs say what a window means for a long track. SA3's `train
on full tracks` is a 285-second window, the model's native length. a track
that fits is used whole, from its first second. a longer one gives a random
285-second stretch each step, so its opening isn't in every sample. that
part hasn't changed; the dialog just says it now. carey's training window
works the same way at the length you set, 45 to 60 seconds by default and
never more than 600. windows over 240 seconds are untested and need far more
VRAM.

acestep.cpp is pinned to v0.1.5 and sa3.cpp to v0.2.4; press `update all
runtimes` to fetch them. carey re-encodes a dataset once on the new runtime.
SA3 re-encodes only the tracks that were being cut short. jerry and
foundation-1 run on the same sa3.cpp package, so they move to v0.2.4 with
it; nothing in generation changed. the other runtime pins stay the same. a
613-second file trained on both published runtimes on CUDA; Vulkan wasn't
run.

this also carries what merged since v0.7.2. every native model panel uses
the same precision dropdown. on a fresh install, start activates the only
downloaded precision itself rather than waiting for `use` in models. LoRA
folder fields describe what to choose in place of a `C:` path example, and
the install and download buttons have more contrast.

SA3's auto-labeling names the model it's actually missing. with the 1.7B
captioning LM downloaded but no carey audio model, it said the captioner was
missing, because one flag covered both. labeling needs carey's audio model
and shared VAE to turn the audio into codes for the LM, so it now names
whichever of those is absent and checks the VAE file before it starts. if
you hit this, download one carey precision and its shared models; the LM
you have is fine.

compatible with gary4juce v5.0.5.

## v0.7.2 - 2026-11-13

gary's runtime setup now accepts retry_music results too. v0.7.1 fixed the
continuation check but left retry expecting only a generated 32 kHz mono
window. a retry also continues the session's original input, even when that
session started with process_audio, so its check now expects the full result
at the recording's sample rate and channel count. retry runtime setup or
migration after updating if it stopped at this check.

the checks still reject truncated or incorrectly formatted audio. generation,
continuation and retry passed against the released audiocraft.cpp v0.1.4
runtime on CUDA; Terry's transform and undo passed in the same verification.
no runtime pins changed for this hotfix.

compatible with gary4juce v5.0.4.

## v0.7.1 - 2026-11-11

gary's runtime setup no longer rejects a valid continuation. audiocraft.cpp
returns the recording before the prompt followed by the generated window,
at the recording's sample rate and channel count. the installer was still
checking for just the generated 32 kHz mono window. its check now expects
the full 44.1 kHz stereo result and still rejects truncated audio. retry
runtime setup or migration if this stopped you on v0.7.0.

SA3 LoRA automation lanes now reach the native server, including the lane
prompts, envelopes and blend settings. the adapter maps each LoRA to its
native path and refuses a runtime that doesn't support lanes rather than
silently dropping the automation. sa3.cpp is pinned to v0.2.3; press
`update all runtimes` to fetch it. the other runtime pins stay the same.

compatible with gary4juce v5.0.4.

## v0.7.0 - 2026-11-08

gary and terry move to audiocraft.cpp, completing the native migration for all
seven services. they share one runtime, with CUDA or Vulkan on Windows. gary
keeps every downloaded model available to gary4juce, with F16, Q8_0 and Q4_K_M
choices for vanya, hoenn_lofi, keygen and the MusicGen base models. existing
Python installations stay usable until their migration checks pass.

fresh installs set up runtimes separately from models. choose CUDA or Vulkan
once on NVIDIA; AMD uses Vulkan. each service has a recommended-download
shortcut that opens models for progress and disappears when its files are
ready. model selection reports the native checks it is running, rather than
claiming to create a Python environment. training controls stay visible and
wait for their runtime and training models; public C++ models need no Hugging
Face token. Python-only precision, flash-attention and Carey XL switches are
hidden on C++ installs. an optional decoder fix that isn't installed is no
longer shown as an error.

the uninstaller's data checkbox now removes default runtime storage beside
the app, including models, outputs and LoRAs. custom and legacy storage are
kept, with their cleanup instructions shown before uninstalling. downloads
buffer disk writes and show transfer speed while retaining resume and checksum
verification.

pinned runtimes: sa3.cpp v0.2.2, audiocraft.cpp v0.1.4, acestep.cpp v0.1.4 and
yuey.cpp v0.3.1. sa3.cpp v0.2.2 fixes negative prompts under CFG, so SA3 renders
that use one with a cfg scale above 1 sound different. audiocraft.cpp v0.1.4
makes continuations append to the input again. fresh installs and migrations
have been tested on NVIDIA; the ROCm preview builds on the same code and still
needs Kostas's AMD validation.

compatible with gary4juce v5.0.3.

## v0.6.0 - 2026-10-31

### carey moves to acestep.cpp

carey is the fourth service off Python. `migrate runtime` installs
[acestep.cpp](https://github.com/betweentwomidnights/acestep.cpp)'s
`ace-server` (pinned at v0.1.3), downloads the models you pick, and starts it
on a private port to run what gary4juce's carey tab sends: a generation, a
continuation and a lego stem, then a render with each language model and DiT
you downloaded. a model too big for the GPU is skipped rather than failing the
check, since downloading it was your call. only when those pass does carey
switch. the models panel covers the 2B and XL DiTs and the language models,
and recommends a precision for each from the GPU the runtime picked, not from
shared iGPU memory.

ace-server has its own job API rather than Python carey's routes, so local C++
carey needs gary4juce v5.0.2, whose carey tab speaks it. the remote backend
serves both APIs, so an older gary4juce keeps working there.

### the rest of carey came with it

LoRA training runs on acestep.cpp's `ace-train`. the training dialog shows
epochs, saves checkpoints as it goes, and can resume from any saved checkpoint,
exactly or weights only. dataset captioning uses ace-server's `/caption`: BPM
and key come from the filename when it has them, then from a local estimate
when it's confident, and only then from the language model. auto-label works
from the sidecar editor too, track by track. LoRAs you trained in Python carey,
or added yourself, publish to the C++ server alongside the new ones.

a published LoRA's dice draw from its captions, its genre lines and their two-
and three-tag subsets, the same pool Python carey built, so the short genre
prompts it trained on come back. on C++ the server reads each LoRA's prompts
from its own adapter info, so `build captions` is gone from the LoRA dialog.

SA3's dataset auto-label used to borrow carey's Python env. on C++ it runs on a
private ace-server with the same captioning rules, which was the last thing
keeping Python carey around.

### cleanup retires Python carey whole

once carey runs on C++, cleanup removes its env, the 16 GB of PyTorch
checkpoints and the bundled Python code. the LoRAs, captions, datasets and
training checkpoints its catalog names are kept. a fresh install sets carey up
on C++ alone.

### sa3.cpp v0.1.8: every seed sounds different

the stable audio runtime moves to
[sa3.cpp v0.1.8](https://github.com/betweentwomidnights/sa3.cpp/releases/tag/v0.1.8),
which matches stable_audio_3 more closely: with the same seed and LoRA, a
local SA3 take now comes out very close to the remote one. the cost is that every seed gives a different result
than it did on v0.1.7, for sa3, jerry and foundation-1 alike. press
`update runtime` under the `stable audio` header to get it.

v0.1.8 also converts a part of some SA3 LoRAs the old converter dropped, so LoRAs
prepared on v0.1.7 should be prepared again. the SA3 LoRA manager marks them
`needs preparing` and counts them in its `prepare for C++` button.

### one list in the SA3 LoRA manager

the manager used to show the C++ registry and the Python one as two lists, and
most LoRAs were in both, each copy with half the buttons. it's one card per
LoRA now, with its readiness, checkpoint, strength, prompt count and remove
or delete on the same card, and the file paths folded away under `files`.

### smaller things

- yuey.cpp is pinned at
  [v0.3.0](https://github.com/betweentwomidnights/yuey.cpp/releases/tag/v0.3.0).
  its web UI can train style adapters now; press `update runtime` in yuey's
  panel to get it. gary4local doesn't have a training UI for yuey yet.

thanks to Kostas for running native carey, its training and the rest of this
on his Radeon before it came to main.

compatible with gary4juce v5.0.2.

## v0.5.0 - 2026-10-17

### sa3, jerry and foundation-1 move to sa3.cpp

the three stable audio services now run on
[sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp), the same GGML runtime
SA3 moved to first. each one migrates on its own: `migrate runtime` installs
the runtime, downloads the tier you pick, and starts the C++ server on a
private port to run the requests gary4juce makes (for foundation-1 that's
randomize, a 4-bar generation and audio-to-audio; for jerry, the model list, a
generation, a smart loop, each downloaded finetune and the dice prompts). only
when those pass does the service switch, and only then is the Python env and
its weights offered for cleanup. it's one-way on purpose; an earlier build
still has the Python services if you need them.

foundation-1 keeps its port, presets and audio-to-audio, and on sa3.cpp
audio-to-audio works across the whole transformation range: with its `gary`
profile, the Python service returned NaN audio at 0.5 and below.

### one runtime, one panel

the three services launch the same sa3.cpp install, so the service list now
shows them under a `stable audio` header. selecting it opens the runtime: its
version, backend and GPU, the one backend picker for all three, and a single
install, update or reinstall that stops whichever of them are running on it
first. the panel also lists each service with its migrate step, and keeps a
short journal of what happened to the runtime: installs, each service's switch
to C++, and each Python cleanup. a migration never reinstalls a runtime another
service already installed, so it can't flip that service's backend.

### fresh installs skip Python for these three

a service that can run on C++ and has no Python environment of its own, which
is every fresh install, now offers `set up runtime` instead of `build env`. the
migration panel does the setup, Python is never built for it, and its models
panel only shows the C++ models, which download without a Hugging Face token.
an install that already has the Python env keeps it until it migrates.

### jerry's finetunes, and the jerry grunge that never loaded

jerry's models panel offers four tiers of the base model and two finetunes,
kickbass and jerry grunge, for whichever tier jerry runs. a finetune you
download is simply in gary4juce's jerry dropdown; switching between them costs
0.05-0.2 seconds, so nothing is kept warm and there's no cache to manage. jerry
grunge brings its dice prompts.

jerry grunge will sound different, and that's the point. the Python loader
renamed a training checkpoint's EMA weights to `diffusion.model.*` while the
model names them `model.*`, and the copy skips keys it doesn't have, so not one
of the 382 finetuned tensors ever loaded: every jerry grunge checkpoint ran as
stable-audio-open-small's base model, here and on the remote backend. the
loader is fixed, refuses to run a finetune without its whole DiT, and jerry
grunge is now its step-320 checkpoint (batch size 128), picked by ear once we
could finally hear them. this needs gary4juce v5.0.1, which lists the
finetunes and loads their dice prompts on localhost.

### smaller things

- downloading or removing a C++ service's models now stops that service
  instead of asking you to. services that only share its runtime keep running.
- C++ model downloads use the same progress bar as the rest of the models
  panel.
- sa3.cpp is pinned at v0.1.7.

compatible with gary4juce v5.0.1.

## v0.4.0 - 2026-10-07

### yuey, the first native service

yuey runs [YuE2](https://github.com/multimodal-art-projection/YuE) through
[yuey.cpp](https://github.com/betweentwomidnights/yuey.cpp) on port 8007. it's
the first service with no Python environment: "install runtime" replaces
"build env". gary4local detects the GPU, downloads yuey's core package plus one
GGML backend (CUDA on NVIDIA, Vulkan on AMD and Intel), checks both against the
SHA-256s pinned in the manifest, unpacks them, and runs `yue2-server --props`
to confirm the backend actually came up before it calls the runtime installed.
if the automatic choice doesn't come up, it tries the next backend and says so
in the panel. there's no CPU runtime: a song takes minutes on a GPU, so on a
CPU yuey would only look broken.

the CUDA runtime (cudart and cuBLAS, about 550 MB) is shared by every native
service, so it installs once under `native-runtimes/`, from its own release on
this repo, `runtime-cudart-12.8.1`. how all of this is packaged, published and
pinned is in [native runtime packages](docs/native-runtime-packages.md), which
sa3.cpp, acestep.cpp and audiocraft.cpp will follow as they come over.

### the yuey panel

the panel shows the runtime's backend and version, a backend override (auto,
cuda or vulkan), and the model tier, picked from the GPU's memory unless you
choose one. a runtime install finishes by downloading the shared models and
the recommended tier, and yuey won't start until they're present.

a generation section sets three server defaults for every client, gary4juce
included: the instrumental method ("official YuE" moves the melody onto an
instrument, "our original" takes it out), whether the instrumental LoRA is
used, and how long a song yuey may write for itself (30-600 seconds, 96 by
default, the same as the remote backend; a continuation is held to it by what
it adds). saving restarts yuey. a request that sets one of these itself still
wins. pre-release installs that saved settings under the old default of 180
move to 96 once; a ceiling anyone actually chose stays.

yuey is pinned at [v0.2.2](https://github.com/betweentwomidnights/yuey.cpp/releases/tag/v0.2.2),
fixing the short-score token-budget failure found with two-bar MIDI. after
updating the app, press `update runtime` on yuey's row: the app update doesn't
replace an already installed native runtime. it also includes v0.2.1's faster
continuations. an 8-bar continuation of a 25-second clip went
from 46s to 31s on an RTX 5070 Laptop over CUDA, and from 37s to 32s over Vulkan.
each job also writes a one-line timing summary to yuey's log, and the log pane
has a "copy log" button, so a slow job can be reported by pasting it.

### storage

the storage window lists native runtimes as runtimes, removed with "remove
runtime" and brought back with "install runtime", and gives each shared runtime
a row of its own. the CUDA runtime can only be removed once nothing installed
uses it: after the last CUDA runtime is removed, or after a switch to Vulkan.

### longer local audio

SA3's default request ceiling and Carey's completion limit are now 380 seconds,
matching gary4juce's localhost controls. SA3 continuation counts source plus
added audio within that total. explicit `SA3_MAX_DURATION` overrides still
apply; the longer accepted duration doesn't guarantee speed or memory use on
every GPU.

the native updater feeds now normalize publication dates to UTC RFC 3339 and
are checked against the built installer and signature before publication.
this fixes the download-only fallback encountered in the AMD previews.

compatible with [gary4juce v5.0.0](https://github.com/betweentwomidnights/gary4juce/releases/tag/v5.0.0).

## v0.4.0-rc.4

yuey now installs [yuey.cpp v0.2.2](https://github.com/betweentwomidnights/yuey.cpp/releases/tag/v0.2.2),
fixing the short-score token-budget failure found with two-bar MIDI. after
updating the app, press `update runtime` on yuey's row; replacing the app alone
doesn't replace an already installed native runtime.

SA3's default request ceiling and Carey's completion limit are now 380 seconds,
matching gary4juce's localhost controls. SA3 continuation counts the source and
added audio against that total. existing explicit SA3_MAX_DURATION overrides
still apply. this raises the accepted duration, not a guarantee of memory use
or generation speed on every GPU.

compatible with gary4juce v5.0.0-rc.4.

## v0.4.0-rc.2

yuey now installs [yuey.cpp v0.2.1](https://github.com/betweentwomidnights/yuey.cpp/releases/tag/v0.2.1),
with faster continuations and a timing summary for each job. existing installs
need to press `update runtime` on yuey's row to replace 0.2.0.

the default natural-length ceiling is now 96 seconds, matching the remote
backend. a natural continuation is limited by the new bars it adds. old preview
settings carrying the former default of 180 move to 96 once; other chosen
limits stay. the log pane also has a `copy log` button for reporting slow jobs.

compatible with gary4juce v5.0.0-rc.3.

## v0.3.2

### foundation-1 inference profiles

Foundation-1 generation and audio-to-audio routes now resolve named sampler
profiles before applying explicit request overrides. `gary_fallback` preserves
the sampler defaults used by existing local generations, while `royalcities`
matches the sampler and sigma range passed by RoyalCities' Gradio UI.

Both routes report the resolved profile, sampler, sigma range, rho, steps, and
guidance in their accepted and completed metadata. Audio-to-audio also keeps
the configured sigma maximum visible while reporting the effective variation
maximum actually passed to the sampler.

### sa3 offline startup

SA3 no longer calls Hugging Face's login helper during service startup. A saved
token is normalized into the environment without a validation request, so a
fully cached model can load and generate while the machine is offline. Missing
model files still use the normal authenticated download path when networking is
available.

compatible with gary4juce v4.0.14.

## v0.3.1

### sa3 decoder squeak fix

SA3 can download and enable the SAME-L decoder LoRA as an optional squeak fix.
It is kept separate from user style LoRAs, then merged into the autoencoder
decoder when the model loads so style-LoRA selection remains unchanged and the
render path has no live LoRA parametrization overhead.

Commit-pinned Hugging Face snapshots are resolved directly, so the downloaded
decoder checkpoint remains loadable offline even when the cache has no
`refs/main` entry. Existing legacy-storage users continue resolving it from
their normal Hugging Face cache, and the old-storage cleanup inventory includes
that managed decoder repository after they move to custom storage.

### sa3 continuation splice

SA3 continuations now regenerate the final 0.2 seconds of the source by default,
then restore the original source over the earlier kept head and use a short
equal-power crossfade into the newly decoded audio. The splice happens before
peak normalization and limiting so chained continuations keep a seamless
boundary without bypassing output shaping. Advanced controls expose the mask
overlap, crossfade, RMS gain matching, and an off switch for source restoration.
Overlap is defensively clamped to retain at least 50 ms of source, and a silent
generated head no longer causes RMS matching to attenuate the restored source.

Runtime service stamps now include a build-time content hash as well as the app
version. Corrected QA installers refresh bundled backend code even when their
semantic version has not changed, while preserving environments and models.

SA3's Underfit model registries and training templates are now tracked instead
of being supplied by an ignored local dashboard folder, making clean Git
checkouts and release-builder checkouts produce the same training bundle.
Generated Python `*.egg-info` directories are also excluded from runtime
staging so local editable installs cannot leak build metadata into a release.

compatible with gary4juce v4.0.14.

## v0.3.0

### custom runtime storage

gary4local no longer assumes all of its mutable data belongs in
`%APPDATA%\Gary4JUCE`. fresh installs put service environments, models, caches,
logs, and Gary-trained LoRAs in `gary4local-data` beside the installed app. if
you choose an install folder on another drive, the large runtime follows it.

existing installs keep using `%APPDATA%\Gary4JUCE` when Gary data is already
there. legacy mode also leaves the Hugging Face cache variables alone, so an
existing `~/.cache/huggingface` remains visible and models don't need to be
downloaded again just because gary4local updated.

the storage panel can choose a different runtime for the next restart. the
saved Hugging Face token and app settings follow automatically. Gary-trained
SA3 and Carey LoRAs can be copied after the move; external LoRAs are left alone
and can be registered again from their original files. copying is deliberately
not moving: the source LoRAs stay where they were until you decide what to do
with them.

old-storage cleanup only unlocks after the app has restarted somewhere else.
it lists exactly which old environments, managed models, and rebuildable caches
it found before anything is removed. it doesn't quietly delete the LoRAs left
behind in the old profile.

big thanks to Kostas for helping us validate all of this on the Radeon/ROCm
build while we tried very hard to break it locally.

### storage maintenance

the storage panel can clear uv's package cache and remove individual service
environments. every model panel can remove models it owns, including
MelodyFlow's model, Carey components, Jerry finetunes, and Foundation-1. model
and environment sizes are shown before cleanup so the large number in Explorer
isn't just a mystery.

Hugging Face snapshots often point at the same blobs, and older Gary installs
could leave both a snapshot copy and its blob behind. size reporting avoids
counting links twice, while cleanup can reclaim a duplicate blob without
removing the surviving model file. the larger scans run away from the UI thread
so opening the storage panel doesn't make the whole app look frozen.

### gary (MusicGen)

gary's generation routes accept a seed now, matching the advanced controls in
gary4juce v4.0.13. the optional fast-generation path can be turned off from the
control center, and its xFormers fallback now reaches generation on machines
where xFormers isn't installed.

startup imports are lighter, audio no longer gets routed through TorchCodec,
and `hf_xet` is installed for model repositories that use Hugging Face's Xet
storage. `pesq`, which gary doesn't use for inference, is no longer part of the
environment.

compatible with gary4juce v4.0.13.

## v0.2.1

### carey (ACE-Step) LoRA trainer

the base/xl-base selector was sending the short aliases `base` and `xl-base`,
which no longer resolve to anything: `MODEL_MAP` is keyed by the real folder
names (`acestep-v15-base`, `acestep-v15-xl-base`). the selector has also moved
into its own **preparation + training model** section, because it decides how
the dataset gets preprocessed as well as what gets trained.

the worse half was `load_silence_latent`. its third search step scanned every
known variant subdirectory and took the first `silence_latent.pt` it found, so
selecting xl-base without its assets downloaded silently trained against base's
latent instead of failing. it now resolves the selected model or raises. if you
had every carey model downloaded, step 2 always matched and you never reached
the fallback — this only shows up on a partial install.

the trainer also gets LoRA catalog controls, refuses to reuse a name that is
already registered, and cleans up checkpoints more carefully when a run ends or
is cancelled.

### sa3

LoRA layer scope is selectable, and the default drops from the full reference
set to `transformer-core`: the seven attention and feed-forward projections in
each of the 24 transformer blocks, 168 adapters, matching the efficient MLX
scope. the full 229-target reference scope and a 228-target variant without the
duration conditioner are both still available for exact recipe parity. 168
trains faster and produces a normal SA3 LoRA checkpoint.

auto-labelling can now pick its captioner, including the 4B ACE-Step model if
you have the VRAM for it. the prompt pool falls back to the bundled dice prompts
when it can't be reached, and LoRAs trained by gary rather than sa3 are cleaned
out instead of sitting in the list.

### terry (MelodyFlow)

**use seed** submits a fixed seed and the box fills in with whatever seed the
last transform ran. worth being straight about why it exists: seed matters far
less for melodyflow transformations than it does for sa3 LoRA blending. it is
here so the same transform can be run on two machines and compared, which is
what testing new hardware needs. every transform draws noise twice — once
sampling the VAE posterior of the encoded prompt in `flow.generate`, and again
per solver step while regularizing — and both come from the global RNG, so one
`torch.manual_seed` before `edit()` covers the whole run. it is not
bit-identical: the VAE encoder's convolutions pick nondeterministic cuDNN
algorithms, so two same-seed euler transforms correlate at 1.000000 without
being byte equal.

terry no longer resamples to 32kHz before editing. that path round-tripped
correctly — input resampled down, output written back down, results matching the
source in pitch and tempo — which is why it survived this long. running at the
model's own 48kHz means it sees more detail in the input. the tradeoff is
length: the 750-latent window at the VAE's 25Hz frame rate is 30 seconds of
48kHz audio, where the 32kHz stream stretched the same window to 45.

finding how much audio fits used to be a binary search with a GPU encode per
iteration, and it caught every exception as "too long", so a failing encoder
became a silent one-second result rather than an error. the latent count is
exactly linear in sample count, so it is one calculation and one encode now.

foundation returns a real message when a host reports an impossible tempo.
savihost sent 3159345 BPM through gary4juce and the reply was a bare 400 with
nothing in the service log; the range check was working, but the response only
carried a plural `errors` key that clients don't read. it now names the value
and the accepted range in both the response and the log.

the `[OK] xformers memory efficient attention available` line prints once per
process instead of roughly 48 times per generation — it runs from
`StreamingMultiheadAttention`'s constructor, and terry rebuilds its model
between requests.

### elsewhere

the model panel shows how much disk each downloaded model is using, and every
LoRA picker remembers the folder you were last in.

compatible with gary4juce v4.0.12.

## v0.2.0

v0.2.0 swaps the SA3 LoRA trainer over to stable-audio-3's own Lightning
trainer instead of the hand-written training loop we were carrying. it's the
same code the inference service already uses, so the training step matches the
reference exactly instead of slowly drifting from it. `pytorch-lightning`
installs itself the first time you train, so you shouldn't need **rebuild env**
for it.

the shared trigger word finally does what you'd expect. it gets prepended to
every caption, so you end up training on `my-trigger, some caption` and the word
comes to mean the style. before this it was *replacing* the caption around 60%
of the time, which meant a lot of steps trained on a bare trigger with nothing
describing the audio. if you trained a LoRA with a trigger word on an older
version, it's worth retraining it. the "prepend shared phrase" toggle in the
prompt editor is gone too — sidecars are just captions now, and the trigger is
handled for you.

two LoRA annoyances are fixed:

- a freshly trained LoRA didn't show up in gary4juce until you opened the
  **add loras** popup. the trainer wrote the catalog, but nothing rebuilt the
  registry until that window happened to open.
- switching a LoRA's training checkpoint while the SA3 service was running
  silently did nothing, because adapters get baked in when the model loads. it
  now reloads the service so the switch actually takes effect.

training should also sit better on 8 GB cards. the VAE and the T5Gemma text
encoder get freed or pushed to CPU once they aren't needed, which is roughly
2 GB back, and the logs now show the caption for each clip plus the trigger word
being applied so you can see what you're actually training on.

compatible with gary4juce v4.0.7.

## v0.1.19

v0.1.19 adds full auto-labeling to the SA3 trainer. it uses the ACE-Step
captioner to pull genre keywords for SA3 prompt sidecars, alongside the local
BPM and key helpers. use **rebuild env** before using the new SA3 trainer
features.

both integrated trainers are more resilient now: caption/preprocessing and
checkpoint checks are stricter, interrupted launchers and child workers recover
cleanly, and Windows now owns managed inference and training processes as a
group so an unexpected app exit cannot leave GPU workers running. closing to
the tray still leaves work running as intended.

compatible with gary4juce v4.0.6.

## v0.1.18

v0.1.18 fixes Carey seed reporting so the seed shown after a random generation
is the seed that actually produced the audio.

ACE-Step LoRA sidecars now treat lyrics as BYOL metadata. the captioner still
helps with captions, genres, BPM, and key metadata, but it no longer writes
LM-hallucinated lyrics into vocal sidecars. the sidecar editor shows a grey
lyrics template instead, so users can paste or write the real words themselves.

compatible with gary4juce v4.0.4.

## v0.1.17

v0.1.17 adds carey seed support for lego, complete, and cover, plus an optional
[ScragVAE](https://huggingface.co/scragnog/Ace-Step-1.5-ScragVAE) decoder
toggle for ACE-Step.

it also keeps the local ACE-Step LoRA trainer moving forward. early testing says
regular `acestep-v15-base` is still the safer lego model when no LoRA is loaded,
while `xl-base` gets much more exciting once you have a matching xl-base LoRA,
especially for vocals and backing vocals.

## v0.1.16

this is a small hotfix for carey environment rebuilds on clean machines.

- pin `trove-classifiers==2026.5.22.10` for Carey's isolated Hatchling build
  environment because the newer `2026.6.1.19` wheel is missing required
  package-name metadata
- treat omitted and explicit `null` sampling controls the same way in gary
- initialize Stable Audio's model duration before validating explicit loop
  bars
- clarify that carey's completion duration means final total duration, not
  seconds appended

compatible with gary4juce v4.0.2.

## v0.1.15

we've got integrated ACE-Step LoRA training now.

- caption and prepare ACE-Step datasets with the 0.6B, 1.7B, or 4B captioner
- edit captions, genres, BPM, key, lyrics, and other sidecar metadata before
  training
- train LoRA or DoRA adapters against regular base or XL-base
- use Min-SNR loss weighting, best-checkpoint tracking, and the experimental
  balanced attention + MLP profile
- offload frozen model components and run a conservative VRAM preflight before
  the first batch
- automatically repair safe missing captioning/training dependencies
- keep standard and XL LoRAs and caption pools isolated automatically
- register completed adapters and their prompt pools with carey

the carey service also handles model offloading more cleanly now, which makes
it much easier to swap between base, turbo, SFT, and XL models while using
gary4juce.

see the [ACE-Step LoRA training guide](docs/ace-step-lora-training.md) for the
honest version of what we've tested and what remains experimental.

fair warning... this trainer has only been tested on a 5070 laptop GPU with
training runs using `ace-step-v15-base`. plz let me know if you have any issues
with `xl-base`.

## v0.1.14

v0.1.14 makes Hugging Face permission failures explicit when downloading gated
Stable Audio 3 models.

- preserves the underlying Hugging Face error when a generic cache error wraps
  a `401` or `403` response
- explains when a fine-grained token needs public gated-repository read access
- labels a stored token as saved rather than implying its permissions have
  already been validated
- places the gated-token permission guide directly on the sa3 model screen
- repairs older sa3 environments by installing missing LoRA training
  dependencies before preprocessing begins
- cancels sa3 LoRA training without flashing PowerShell or taskkill windows

## v0.1.13

v0.1.13 hardens Hugging Face onboarding and model downloads, especially for
users who are new to gated repositories and fine-grained access tokens.

- adds an in-app visual guide for enabling public gated-repository access on a
  fine-grained Hugging Face token
- shows actionable model-download errors directly in the model list
- uses Hugging Face's official snapshot downloader for resumable downloads and
  reliable cache layout on Windows
- detects incomplete sa3 snapshots instead of presenting them as ready
- loads complete Stable Audio 3 Medium and bundled T5Gemma files directly from
  the local cache, avoiding unnecessary Hub checks during inference

## v0.1.12

v0.1.12 adds Stable Audio 3 LoRA training directly to the Windows control
center. the trainer is a focused integration of
[dada-bots' underfit project](https://github.com/dada-bots/underfit), adapted
to use gary4local's existing sa3 environment, saved Hugging Face token, model
storage, and LoRA registry.

- choose an audio dataset, edit optional text-sidecar prompts, and start
  training with practical defaults for consumer NVIDIA GPUs
- follow selectable, auto-scrolling logs and persisted job progress, or cancel
  preprocessing and training from the same window
- copy completed `.safetensors` adapters into gary4local's sa3 LoRA folder and
  register them for generation automatically
- optionally normalize each track's encoded latent RMS to the base-model target
  before training
- align sampler latents with the decoder's device and precision before decode
- convert half-precision models before moving them to the GPU to reduce peak
  loading memory
