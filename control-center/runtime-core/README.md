# headless gary4local

run gary4local's GPU services from a Linux terminal, with model downloads
and LoRA training built in. use gary4juce or the service APIs for generation.
you'll need a GPU with a working Vulkan driver.

## install

download a headless archive from the [latest release](https://github.com/betweentwomidnights/gary-localhost-installer/releases/latest):

- `linux-x64` for an x64 PC.
- `linux-arm64` for a DGX Spark or another arm64 machine.

from the folder containing your download, extract it and run its installer:

```sh
mkdir gary-install
tar -xzf gary4local-server-linux-x64-experimental.tar.gz -C gary-install
sh gary-install/install-gary.sh
export PATH="$HOME/.local/bin:$PATH"
gary
```

for arm64, use the `linux-arm64` filename in the extraction command.

the installer copies Gary into `~/.local/share/gary4local/headless-app/` and
creates `~/.local/bin/gary`, which always runs the current version. after that
you can delete the `gary-install` folder. if `~/.local/bin` isn't already on
your PATH, add the export line to your shell's startup file once.

later versions install themselves with `gary update`. see [updating](#updating).

## start your first service

inside Gary, type:

```text
install sa3
models sa3
start sa3
```

`install` downloads the runtime and checks the GPU. `models` lets you choose
and download a model and precision. Gary manages the storage folders for you.
`start` launches the service and displays its address in the service table.

commands work with or without a leading slash. when a command needs a service,
you can name it or use the arrow-key picker. Enter selects; Esc goes back.

| service name | model |
| --- | --- |
| `sa3` | Stable Audio 3 |
| `gary` | MusicGen |
| `melodyflow` | MelodyFlow |
| `stable-audio` | Stable Audio Open |
| `carey` | ACE-Step |
| `foundation` | Foundation-1 |
| `yuey` | YuE2 |
| `acemusic` | ACE Music V1 Flash |

## everyday commands

| command | what it does |
| --- | --- |
| `start sa3` / `stop sa3` | start or stop one service |
| `start all` / `stop all` | start prepared services or stop running services |
| `status` | show which services are live and their addresses |
| `models sa3` | download, select or remove model variants |
| `logs sa3` | show the service's log-file path |
| `doctor sa3` | check setup when a service won't start |
| `listen on` / `listen off` | open or close the [LAN listener](#the-lan-listener) for gary4juce on another computer |
| `help` | show the available commands |
| `quit` | leave Gary and stop services started by this console |

`start all` skips services that still need runtimes or models. keep Gary open
while using the services it started.

the client ports match desktop gary4local, including SA3 on port 8006 and carey
on port 8003. the services listen on loopback, so only this machine can reach
them. for a DAW on another computer, turn on the
[LAN listener](#the-lan-listener).

## using Gary from another computer

a lot of people running headless Gary will have their DAW on a different
machine. the services only listen on loopback, so something has to bridge the
two. Gary has a LAN listener for that, built in and off until you turn it on.
[Tailscale](#with-tailscale) and [SSH](#with-ssh) still work too.

### the LAN listener

inside Gary, type:

```text
listen on
```

Gary opens port 8020 on your local network and prints what gary4juce needs.
the pairing token is shown this once:

```text
In gary4juce, open gary settings > gary4local host and enter:
  host:           192.168.1.50
  pairing token:  gary-7k3mq-xe9wd-2hb4r-tn6vz
```

enter those two in gary4juce's `gary4local host...` dialog, save, and switch the
backend to local. the host is just the address, without `http://` or the port.
the token field needs a gary4juce build newer than v5.0.7.

the services themselves stay on loopback. the listener forwards each request to
the service named by the first part of its path, so
`http://gary-machine:8020/sa3/health` reaches SA3 on port 8006. every request
has to carry the token, and anything without it gets a `401` before it reaches
a service. generation, uploads and downloads stream straight through.

| command | what it does |
| --- | --- |
| `listen` | show whether it's on, its address, and how many requests it refused |
| `listen on` | open port 8020 now and every time Gary starts; creates a token if there isn't one |
| `listen off` | close the port and keep the token for next time |
| `listen rotate` | print a new token; the old one stops working straight away |
| `listen revoke` | delete the token and close the port; no computer can connect |

lost the token? use `listen rotate` and paste the new one into gary4juce. Gary
only stores a hash of it, so it can't show you the old one.

the listener runs while the console is open. if you start services with
`gary start` or a systemd unit instead, run it on its own:

```sh
gary listen
```

`gary listen status`, `on`, `off`, `rotate` and `revoke` work from scripts too.
add `--json` for the [agent protocol](../../docs/headless-agent-workflow.md).
rotating or revoking from another terminal applies immediately to a listener
that's already running.

if the machine has a firewall, allow the port, for example
`sudo ufw allow 8020/tcp`. to change the port, or to listen on one interface
only, edit `port` or `bind` in `~/.config/gary4local/headless/listener.json`
while the listener is off.

#### what the token does and doesn't protect

there's no TLS yet. the token and your audio cross the network unencrypted,
so anyone who can watch traffic on that network can read both, and could reuse
the token. use the listener on a home or studio network you trust, not on
public or shared wifi. on networks you don't trust, use Tailscale or SSH, which
encrypt everything.

what the token does stop is a random device on the same network using your GPU,
or reading what you've generated. tokens carry 100 random bits and are compared
in constant time, so they can't be guessed. browsers on the network can't reach
the services either, because they'd need the token too.

other clients can use the listener the same way:

```sh
curl -H "Authorization: Bearer gary-7k3mq-xe9wd-2hb4r-tn6vz" http://gary-machine:8020/sa3/health
```

| path prefix | service | loopback port |
| --- | --- | --- |
| `/gary` | `gary` | 8000 |
| `/terry` or `/melodyflow` | `melodyflow` | 8002 |
| `/carey` | `carey` | 8003 |
| `/jerry` or `/stable-audio` | `stable-audio` | 8005 |
| `/sa3` | `sa3` | 8006 |
| `/yuey` | `yuey` | 8007 |
| `/acemusic` | `acemusic` | 8009 |
| `/foundation` | `foundation` | 8015 |

a stopped service answers `502` with `service_offline`, so gary4juce shows it
as offline.

### with Tailscale

put both machines on the same tailnet. then, on the machine running Gary,
forward the port of each service you've started:

```sh
for p in 8003 8006 8007 8015; do
  sudo tailscale serve --bg --tcp $p tcp://127.0.0.1:$p
done
```

that example covers carey, SA3, yuey and foundation. swap in the loopback ports
from the table above for whatever you're running.

`tailscale serve status` should list each forward as `(tailnet only)`.
nothing gets exposed to the public internet; the ports are only reachable
from your tailnet.

then in gary4juce, open gary settings, choose `gary4local host...`, enter the
Gary machine's tailnet name or IP, leave the token empty, and switch the
backend to local. services you haven't started just show as offline. the host
setting needs a gary4juce build newer than v5.0.6.

i've tested this with headless Gary on a DGX Spark and gary4juce on a Windows
PC. health checks came back in about 15-30 ms over the tailnet.

`--bg` keeps the forwards running, across reboots too, until you remove them:

```sh
sudo tailscale serve reset
```

`reset` clears every serve config on the machine, not just Gary's. if you use
`tailscale serve` for anything else, check `tailscale serve status` first.

### with SSH

forward each port to the same port on the DAW machine and leave gary4juce's
host empty, so it keeps using this computer:

```sh
ssh -N -L 8006:127.0.0.1:8006 -L 8003:127.0.0.1:8003 you@gary-machine
```

add one `-L` per service. stop any gary4local services on the DAW machine that
use those ports first.

## choosing models

`models` shows the downloaded variants, active precision and download size.
where the runtime supplies a GPU recommendation, Gary uses it to suggest a
precision. stop the service before changing its selection or removing weights.

carey keeps a separate selection for each model, so you can use BF16 for 2B and
Q8_0 for XL, for example. to delete a variant, select it in `models` and choose
**Remove weights**. Gary asks for confirmation.

## ACE Music

```text
install acemusic
models acemusic
start acemusic
```

that covers **create**, and anything that starts from a score. two features borrow
from yuey or need extra files. add what you want, then restart ACE Music:

- **remix and continue from a recording's score:** `install yuey` and
  `models yuey`. ACE Music uses yuey's transcriber, and yuey doesn't have to be
  running.
- **audio continuation:** the yuey setup above, FFmpeg with libsoxr on your
  PATH, and `flash-tokenizer.gguf` and `flash-translator.gguf` in the
  `acemusic` models folder. Gary doesn't download those two; the
  [acemusic.cpp README](https://github.com/betweentwomidnights/acemusic.cpp#continue-from-source-audio)
  shows how to convert them.

`doctor acemusic` shows whether each one is ready.

when you let ACE Music choose the length, it stops at 120 seconds. to raise
that, up to 600, stop it and add this line inside the braces of
`sa3.json.services/acemusic.json` in Gary's configuration folder:

```json
"natural_max_seconds": 300,
```

## LoRAs and training

```text
train lora sa3
train lora carey
```

stop that service first. the wizard asks for your dataset folder, offers
auto-labeling, lets you review or edit sidecars, then walks through training
settings. during sidecar review, `label` fills missing labels and `label all`
relabels every track, with confirmation before replacing existing labels.

use `training` for progress and log paths, and `cancel` to stop at a checkpoint
boundary. completed runs add their LoRA and dice prompts automatically.

to import an existing adapter, use `add lora sa3` or `add lora carey`. SA3 takes
GGUF or safetensors; carey takes a PEFT folder and asks whether it's for 2B or XL.
use `loras sa3` or `loras carey` to browse adapters and select a saved training
checkpoint. stop the service before changing checkpoints, then start it again
to make the adapter available to clients.

## storage and desktop

Gary manages its configuration and model storage automatically. the normal
Linux locations are `~/.config/gary4local/headless/` for configuration and
`~/.local/share/gary4local/headless/` for runtimes.

standard installations share desktop's models and its SA3/carey LoRA library,
including training history, checkpoint selections and dice prompts. both follow
the storage location selected in desktop, so a machine keeps one copy of each
model. on a machine without desktop, Gary uses desktop's default location, and
installing desktop later finds the models already there. runtimes and runtime
settings stay separate, because each app pins its own versions.

a download that the other app is already making waits for it instead of
starting over. removing a model removes it for both apps; a service that's
already running keeps working until it restarts. stop a service in one
interface before using its LoRA library from the other.

installations from before models were shared merge their own models into
desktop's folder the first time Gary starts, or the first time `serve`,
`download-models` or `install` runs. copies desktop already has are deleted,
the rest are moved, and Gary says how much it moved and freed. a file that
differs from desktop's and from the published one is set aside under
`models-unmerged` in the runtime folder instead of being deleted. a profile
with its own `models_dir` keeps using it.

## updating

inside Gary, type `update`. from a shell, run:

```sh
gary update
```

Gary checks its update feed, shows the new version and its notes, and asks
before installing anything. the console also prints a line when it opens if a
newer version is out. `gary update --check` only reports, and
`gary update --check --json` gives scripts the same answer.

an update downloads the new archive, checks its signature and checksum,
installs it beside the version you have, and switches over in one step. quit
Gary and open it again to use the new version.

it won't run while a service, a runtime or model install, or training is
running, so stop services and let training finish (or cancel it) first. it
never changes your config, runtimes, models or LoRA library. if the new
version pins a newer runtime, `start` tells you to run `install` for that
service, as usual.

to go back to the version you had before:

```sh
gary update --rollback
```

Gary keeps the current version and the one before it. running `gary update`
again later reinstalls the newest.

to stop the console checking when it opens, set
`GARY4LOCAL_HEADLESS_UPDATE_CHECK=0`.

### from an archive without `gary update`

the headless archives released with gary4local v0.7.6 and earlier can't update
themselves, so update those by hand once. finish training, stop services and
quit Gary, then install the new archive with `--replace`:

```sh
mkdir gary-install
tar -xzf gary4local-server-linux-x64-experimental.tar.gz -C gary-install
sh gary-install/install-gary.sh --replace
```

`--replace` moves your old launcher aside to `~/.local/bin/gary.previous`
instead of refusing to touch it. if you installed with `--config FILE`, pass it
again. your model and library storage stay where they are. once the new version
runs, you can delete `gary.previous`, the old extracted folder and
`gary-install`.

## automation

`gary COMMAND --json` provides the noninteractive interface. the separate
[agent guide](../../docs/headless-agent-workflow.md) covers discovery, explicit
configuration and service supervision. training currently uses the interactive
console. that guide is also bundled as `AGENT-WORKFLOW.md` in the archive.
