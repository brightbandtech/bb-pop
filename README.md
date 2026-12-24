# bb-pop

Inference code for two observation-space weather forecast models that forecast satellite, radiosonde, aircraft,
surface and other observations directly, with no gridded analysis or physical model in between:

- **BB-POP**: probabilistic (ensemble); each member draws its own noise.
- **BB-DOP**: deterministic.

Both read 1.5° gridded observation stores (one zarr per product, 6-hourly frames) and forecast every product on the
same grid in 6 h steps. They can also decode at any point and time inside the forecast.

## Install

```bash
git clone https://github.com/brightbandtech/bb-pop && cd bb-pop
uv sync                      # Python 3.12, torch 2.9 (CUDA 12.8 wheels on Linux; CPU elsewhere)
uv run arraylake auth login  # the observation stores are read from Arraylake (an Earthmover account); not for --demo
```

The models run on a CUDA or Intel GPU (bf16, compiled `flex_attention`) or on the CPU (float32, exact attention). A
10-day BB-DOP forecast takes about two minutes on an A100, including reading the inputs and writing the output. GPU and
CPU forecasts agree to about 1 % of the 12 h forecast error. On the GPU, BB-POP runs `--chunk` members together (default
4), at about 8 GB of GPU memory per member: about 40 GB for the default, or use `--chunk 1` on a 12 or 16 GB GPU.

**Intel GPUs** need the XPU build of torch. The lock file holds the CUDA one, so install with `uv pip`, and use the
environment directly: `uv sync` and `uv run` would put the CUDA build back.

```bash
uv venv && source .venv/bin/activate
uv pip install --torch-backend xpu -e .
python -m bbpop.forecast --demo --out ./demo_fc
```

## Try the demo

```bash
uv run python -m bbpop.forecast --demo --out ./demo_fc
```

This downloads the BB-DOP checkpoint (about 1.1 GB) and the input frames for one init (about 130 MB) from Hugging Face,
then forecasts 12 h from 2026-08-07T00, when Typhoon Dolphin was near Okinawa; no observation stores or Arraylake
account are needed. It takes a few minutes on a laptop. Add `--steps 12` for 3 days, or
`--model bb-pop --members 4` for an ensemble (GPU recommended).

## Run a forecast

```bash
uv run python -m bbpop.forecast --model bb-dop --init 2025-07-01T00 --steps 40 --out ./fc
```

| option | default | |
|---|---|---|
| `--model` | `bb-dop` | `bb-dop`, `bb-pop`, or a checkpoint path or URL |
| `--init` | | 00, 06, 12 or 18 UTC |
| `--steps` | 40 | 6 h steps (40 = 10 days) |
| `--members`, `--seed` | 1, 0 | ensemble members (BB-POP); member `m` of seed `s` is the same in every run |
| `--products` | every forecast product | comma-separated, e.g. `upper,surface` |
| `--precision` | bf16 on GPU, fp32 on CPU | as the models were trained and tested |
| `--chunk` | 4 | members run together on the GPU |
| `--obs-root`, `--stores` | the published stores | read other stores, such as a [local copy](#input-data); see `--help` |
| `--save-latents` | off | also write `latents.pt`, for point decodes later |

This writes `./fc/<product>.zarr`, one per forecast product, with dims `(member, time, latitude, longitude)` =
`(members, steps, 121, 240)` and one float32 variable per channel in physical units (units and descriptions in the
attributes and in [`channels.yaml`](src/bbpop/channels.yaml)). Each frame is written as soon as it is decoded, so
memory does not grow with lead time. Each frame is the forecast of that product's observation at the frame time and
the cell centre, by a reference instrument (the "neutral query"; see [`neutral.py`](src/bbpop/neutral.py)).

## Input data

We provide 21 months of observations, already gridded and ready to initialize the models, every 6 hours:

- **Validation:** 2025-01-01 to 2025-12-31
- **Test:** 2026-01-01 to 2026-10-01

The data is on Arraylake as
[`brightband/bb-pop-inputs`](https://app.earthmover.io/marketplace/brightband/bb-pop-inputs-gridded-global-observations)
(tag `v1`). It is a fixed historical dataset. You'll need an [Earthmover account](https://app.earthmover.io) (free, only
takes a minute).

For many forecasts, copy the data locally first:

```bash
uv run python -m bbpop.copy --model bb-dop --year 2025 --out /data/obs   # about 12 GB; --start / --end for other ranges
uv run python -m bbpop.forecast --model bb-dop --init 2025-01-01T00 --obs-root /data/obs --out ./fc
```

## Python and point decodes

```python
import numpy as np
from bbpop import checkpoint, forecast
from bbpop.data import ObservationSource

model = checkpoint.load("bb-pop")  # the released checkpoint (Hugging Face), or a path or URL
obs = ObservationSource()  # the published stores, or a root as for --obs-root
forecast.write(model, obs, "2025-07-01T00", 8, "./fc", members=4)  # <product>.zarr, as the CLI writes

fc = forecast.run(model, obs, "2025-07-01T00", n_steps=8, members=4)  # keeps the latents; or Forecast.load(...)
grids = fc.to_xarray()  # {product: xr.Dataset}, the same grids in memory
out = fc.decode("surface", lat=[40.01], lon=[-105.27], time=np.datetime64("2025-07-02T09:30"), SELV=[1.63])
out["TMDB"]  # (members, 1) temperature, K
```

The decoders never need the grid, so `decode` works at any points and any time from init + 3 h to the last step.
Keyword arguments set the product's query channels (`SELV`, station elevation in km, above); their names and units
are in `channels.yaml` and `bbpop.decode.query_names(model, product)`, and an unknown one raises `KeyError` with the
list. Anything not given takes the neutral query. `group=` picks one group of a grouped product (`aircraft`
pressure layers such as `L250`, `amv` bands, `marine` `SHIP` / `BUOY`, `gnssro_per_level` heights such as `Z050`).
For `upper`, each level's drift relative to the launch is a query channel, 0 by default (a vertical sounding).

**Observation noise (BB-POP).** BB-POP also learned each channel's per-report noise. It is off by default; turn it
on when scoring an ensemble against observations, so that the spread includes measurement noise:
`fc.decode(..., obs_noise=True, n_reports=n)`, `fc.to_xarray(obs_noise=True)` or `--obs-noise`.

## The model

A forecast reads the 4 frames ending at the init time (init − 18 h … init). Each frame holds every product's
observations in a 6 h window, gridded to 1.5° cells: channel values, a validity mask, and per-cell metadata such as
report time and position, view angles, platform and station elevation. It runs in three stages:

1. **Encoder.** Per cell, each product's channels are embedded and pooled by attention across products and frames.
   A 16-layer graph transformer (each cell attends to cells within 15° great-circle distance) then maps them to a
   latent state z₀ (512 channels per cell).
2. **Processor.** An 8-layer graph transformer steps the latent state 6 h at a time: z_{k+1} = z_k + P(z_k, …).
3. **Decoders.** One small MLP per product reads the latent state, sampled at a point and interpolated in time, plus
   that product's query metadata, and predicts its channels.

BB-POP adds Gaussian noise vectors through conditional (FiLM) layer norms: one draw per member in the encoder, and
a fresh draw each processor step. Every (seed, init time, member) draws its own stream, so a forecast repeats
exactly from its seed.

## Known issues

This section keeps track of known issues with the BB-POP and BB-DOP models.

- **Weak north-south winds in the Southern Hemisphere.** In both models, forecasts of the north-south wind component (V)
  are too weak in the Southern Hemisphere midlatitudes, mainly in the lower and middle troposphere.

## Tests

```bash
uv run pytest                                  # unit tests; CI runs these on every pull request
BBPOP_GOLDENS=<golden bundle> uv run pytest    # + reference forecasts: fp32 on CPU, bf16 on CUDA
```

The reference forecasts ("goldens") come from the training code, with the same input batches and noise draws. On
the same GPU kernel the release matches them bit for bit, in fp32 and bf16; across kernels (CPU vs GPU) the median
channel differs by under 1 % of its 12 h forecast error. `--release` runs every reference case.

## Checkpoints

`checkpoint.load("bb-pop")` and `--model bb-pop` download the checkpoints from the Hugging Face model repo
[`brightband/bb-pop`](https://huggingface.co/brightband/bb-pop), which holds both models and the demo inputs.

## License

The code is released under the [Apache License 2.0](LICENSE). The checkpoints are released separately, under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial).
