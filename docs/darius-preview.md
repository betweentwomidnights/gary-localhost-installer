# Darius preview

Darius runs MRT3 as one native service. The supported model tiers in this preview are base Q4_K_M and base Q8_0. Start with Q4_K_M on an 8 GB GPU. The model catalog pins the transformer and SpectroStream GGUFs to the [public `thepatch` revision](https://huggingface.co/thepatch/Magenta-RealTime-3-GGUF/tree/c9924b9df4d30ead750c178499b590736fa69891) and the shared MusicCoCa text files to [Google's MRT3 revision](https://huggingface.co/google/magenta-realtime-3/tree/d432ee581d834114ee99e1b11cca1b1d91f5b61b/resources/musiccoca).

The headless preview accepts the same verified local core and backend archives as other native runtimes. Its profile has `service` set to `darius`, `model` set to `base`, and `encoding` set to `q4_k_m` or `q8_0`. Set `device` to an exact GPU name from the server's `--props` output. Omit `models_dir` for managed downloads. Use a dedicated `runtime_root`, a loopback `public_port`, and the archive paths and checksums from the package's `SHA256SUMS`.

```sh
gary install --config /absolute/path/darius.json
gary download-models --config /absolute/path/darius.json
gary serve --config /absolute/path/darius.json
```

The service port carries the native `POST /render` and `/stream` endpoints. A local Jam client can use that port directly. A remote Jam client can use the existing SSH tunnel to the service port. The authenticated gary4local LAN listener exposes Darius HTTP through `/darius`. Live WebSocket traffic currently uses the native service port or the tunnel.

The desktop preview uses the Control Center's existing `GARY4LOCAL_NATIVE_PACKAGE_DIR` override. Point it at the local candidate folder containing the core and Vulkan ZIPs plus `SHA256SUMS` (or the Linux platform's checksum file). A matching pair adds Darius to the service list. Install the runtime, then download the recommended model bundle or choose the shared files and a transformer under Models. The app starts the native server on port 8008, next to the other gary4local services. Q4_K_M is preferred when both transformers are installed.

The regular desktop release will use the same install and download paths with GitHub package pins in the bundled manifest.
