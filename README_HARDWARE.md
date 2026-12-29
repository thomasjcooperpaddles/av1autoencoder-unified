# AV1 Pipeline on different graphics cards

Code version **V0.320** (2026-12-29). One build for every card. Until 0.311 there were three
fork repositories, `av1autoencoder-rtx50`, `-rtx40` and `-rtx30`. Their code was already
identical; only a few settings told them apart. Those settings now sit in one table in
`av1_hardware.py`, and the installer writes the right row for the card it finds.

## How the card is picked

The Windows installer writes the config, then runs one more step, "Matching the settings to
this computer". That step runs:

    python av1_hardware.py --apply <install folder>

which:

1. asks `nvidia-smi` for the first card's name, compute capability, memory and driver
   (drivers older than about 510 cannot report compute capability; then the name decides,
   using the same rules as `gpu_generation()` in the pipeline);
2. picks a profile from the compute capability: 12.x and 10.x Blackwell, 8.9 Ada, the rest
   of 8.x Ampere, 9.0 Hopper, below 8 Turing and older;
3. writes `encoder`, `sr_backend` and `gpu_temp_max_c` into `av1_pipeline_config.txt`, plus
   `hardware_profile` and `hardware_detected`, which say what it found (the pipeline does
   not read those two);
4. changes `"encoder"` in `gui_settings.json` too, if that file exists. The window passes
   its encoder on the command line, which outranks the config, so a window left on nvenc
   would stop every run on an RTX 30 card.

The step is optional. If it fails, the config keeps `encoder = auto`, `sr_backend = auto`
and `gpu_temp_max_c = 80`, which run on every card; the installer log says to set
`sr_backend = cuda` by hand on an RTX 40 card.

The macOS installer does not run it. A Mac has no NVIDIA card, so it writes
`hardware_profile = apple` itself and keeps its own settings.

After changing the card in a machine, or on a copy that was never installed (a git clone):

    python av1_hardware.py                          what it finds, changes nothing
    python av1_hardware.py --apply <folder> --dry-run   what it would change
    python av1_hardware.py --apply <folder>         write it
    python av1_hardware.py --apply <folder> --profile rtx30   skip the detection

## The settings that change with the card

| Profile | Cards | `encoder` | `sr_backend` | `gpu_temp_max_c` |
|---|---|---|---|---|
| `rtx50` | RTX 50 (Blackwell, sm_120) | auto | auto | 80 |
| `rtx40` | RTX 40 and pro Ada (sm_89) | auto | **cuda** | **83** |
| `rtx30` | RTX 30 and RTX A-series (Ampere, sm_80 to sm_87) | **svtav1** | auto | 80 |
| `nvidia_older` | Turing, Pascal and older; Hopper (no NVENC at all) | **svtav1** | auto | 80 |
| `nvidia_unknown` | a card the table does not know | auto | auto | 80 |
| `cpu` | no NVIDIA card | **svtav1** | auto | 80 |
| `apple` | a Mac | auto (macOS installer) | auto | 80 |

Why each value:

- **`encoder`.** AV1 encode arrived in NVENC with Ada. Where the card has it, `auto` encodes
  on the GPU and drops to the CPU if ffmpeg and the driver disagree on the NVENC version;
  that has always been the installer's rule for a machine it has not seen. Where the card
  has no AV1 encoder, `svtav1` goes straight to the CPU. `nvenc` there would stop the run at
  startup, and `auto` would run a GPU test that can only fail.
- **`sr_backend`.** `auto` takes CUDA only when torch lists the card's exact architecture.
  torch 2.11.0+cu128 (from 0.313) lists sm_75, 80, 86, 90, 100 and 120. It has no sm_89, so on RTX 40
  `auto` would send every upscale to the 2022 ncnn binary. Kernels built for sm_86 run on
  sm_89 (NVIDIA's rule: same major version, equal or higher minor), so `cuda` is safe there.
  If torch cannot start at all under `cuda`, the run uses lanczos, not ncnn.
- **`gpu_temp_max_c`.** 80 was set on an RTX 5060 Ti. Ada cards, the laptop
  parts above all, run at 75 to 85 C under load by design and slow themselves near 87 C;
  at 80 a laptop would sit out much of a batch. The check only holds back the next job.

Two things the profiles deliberately do not do:

- They do not write `nvenc`. With nvenc, a broken NVENC stops the run instead of quietly taking hours
  on the CPU. The repository's own config keeps `encoder = nvenc`, with
  `hardware_profile` blank. Set nvenc by hand on any machine that should behave the same.
- They do not change `sr_backend()` itself. A same-major match there would be the cleaner
  fix for RTX 40, but it is a change to the upscaler's choice on every card.

## RTX 50 (Blackwell): tested

Tested on an RTX 5060 Ti 16 GB, compute 12.0 (`sm_120`).

- NVENC with AV1. The startup preflight runs a real 8-bit and 10-bit encode and picks
  `av1_nvenc`.
- The upscaler is on CUDA because torch has real sm_120 kernels. The old ncnn/Vulkan binary
  locked the test machine up on Blackwell (64 KB resource alignment), which is why the upscaler
  moved to CUDA (CHANGELOG.md, 0.249).
- 16 GB: `sr_vram_mb = 15000` under the 98 pct ceiling; `sr_tile_max = 896` is the largest
  tile tested safe. The 0.294 TensorRT speed figures were taken on this card.

## RTX 40 (Ada): tested

Tested on an RTX 4070 Laptop GPU 8 GB, compute 8.9 (`sm_89`), one NVENC engine: selftest, two 5-minute samples, and the 0.310 and 0.311 runs.

- 8 GB: the reserve works out at about 1.7 GB (21 pct), and tiles come to about 768 at x2.
- TensorRT engines built on this chip (engine builds only, no frames):

| Model | Build | Engine memory | Reload from cache |
|---|---|---|---|
| realesr-general-x4v3 (default) | 17.4 s | 289 MB | 0.1 s |
| realesr-animevideov3 | 14.4 s | 289 MB | 0.0 s |
| realesrgan-x4plus-anime | none: RRDB networks stay on PyTorch, by design | | |

  fp16 uses Ada's 4th-generation tensor cores. Profile 928 (tile 896 plus 2 x 16 pad)
  covers every tile the pipeline picks on 8 GB.
- Considered and not done, because each changes what the encoder makes and needs a test run: FP8 TensorRT (needs a calibrated model), builder optimisation level 5,
  split-frame encoding (the 4070 Laptop GPU has one NVENC engine, so it gains nothing), and
  `sr_tile_max` above 896 on 16 to 24 GB Ada boards.

## RTX 30 (Ampere): untested

No RTX 30 card was available. Everything here is worked out from the code and from what the
RTX 40 testing showed. Run the selftest, then one short clip, before a batch.

- **No AV1 encoder in the card.** RTX 30 decodes AV1 but cannot encode it, so every encode
  runs on the CPU with libsvtav1. libsvtav1 at `svtav1_preset = 6` takes hours per feature.
  The code does not lower the preset to save time; lower it in the config to trade quality
  for time. `cpu_max_pct = 88` leaves some CPU for the desktop.
- **The upscaler stays on the GPU.** torch lists sm_86, so `auto` picks CUDA. The TensorRT
  engine builds for sm_86 on first use and needs 3072 MB free; a 4 or 6 GB laptop part may
  not have it, and then the upscaler runs on PyTorch and the log says "TensorRT not used".
- **Video memory reserve.** With no NVENC session on the card it drops to 700 MB
  (`SR_VRAM_RESERVE_MIN_MB`), so the upscaler gets bigger tiles than on an RTX 40 card of the
  same size.
- **Decoding runs on the CPU too (a known limit, not fixed).** The preflight tests GPU
  decoding only after an NVENC test passes, and with `encoder = svtav1` there is no NVENC
  test, so `hwaccel` is never tried. Ampere's NVDEC could decode the sources. Testing
  hwaccel whenever an NVIDIA card is present would fix it; try that on a real RTX 30 card
  first.
- The project's rules decline SVT-AV1 for features on cards that have AV1 NVENC. RTX 30 has
  none, so the CPU encoder is the only way to make AV1 here.
- First run on a real card: check the preflight line (`encoder: libsvtav1 on the CPU`), the
  upscaler line (`upscaler: CUDA ... sm_86`), and whether the TensorRT engine built.

## Other machines

- **Older NVIDIA cards and Hopper** get the RTX 30 settings. Pascal (sm_61) is not in
  torch's list, so `auto` upscales with ncnn there.
- **No NVIDIA card** (AMD, Intel): CPU encode; the upscaler uses ncnn/Vulkan if its binary
  is installed.
- **A card the table does not know** (a newer generation, say): `auto` everywhere, so the
  preflight's real test encode decides.

## What every card shares

- **The video memory reserve** is 21 pct of the board, capped at `sr_vram_reserve_mb`
  (3400 MB), and drops to 700 MB when the encode is not on the GPU (`sr_vram_reserve`).
  Tile size comes from the memory actually free (`sr_tile_for`), so a smaller board gets a
  smaller tile rather than a driver reset.
- **The TensorRT engine** is built once per card into `models_cuda\trt_cache`, about 20 s.
  Its cache key holds the model, a hash of the weights, the profile size, the TensorRT
  version and its CUDA flavour (`cu12` or `cu13`, from 0.313) and the architecture
  (`sm_XX`), and the metadata records the card's name, so
  another card's engine is never loaded. A driver update keeps the engines; a TensorRT
  update rebuilds them.
- **NVENC** runs p7 with `-tune uhq` where the build has it, worth about 16 to 19 pct bitrate
  over `hq` on Blackwell, and one GPU job at a time.
- **The heat check** only holds back the next job; it never stops one.

## Per-machine copies

Folders, scratch disk and the launcher are not part of the profile. The installer writes
them itself: the folders from its window, scratch chosen at run time, and a launcher that
calls `pythonw` on PATH. The repository's own `gui_settings.json` holds
example folders.
