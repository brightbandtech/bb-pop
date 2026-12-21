# bb-pop

Inference code for two observation-space weather forecast models that forecast satellite, radiosonde, aircraft,
surface and other observations directly, with no gridded analysis or physical model in between:

- **BB-POP**: probabilistic (ensemble); each member draws its own noise.
- **BB-DOP**: deterministic.

Both read 1.5° gridded observation stores (one zarr per product, 6-hourly frames) and forecast every product on the
same grid in 6 h steps. They can also decode at any point and time inside the forecast.

## Install

```bash
git clone <this repository> && cd bb-pop
uv sync                      # Python 3.12, torch 2.9 (CUDA 12.8 wheels on Linux; CPU elsewhere)
uv run arraylake auth login  # the observation stores are read from Arraylake (an Earthmover account); not for --demo
```

The models run on a CUDA GPU (bf16, compiled `flex_attention`; a 10-day BB-DOP forecast takes about a minute end to
end on an H100, of which the model itself is a few seconds: the rest is reading the input frames, decoding and writing
zarr) or on the CPU (float32, an exact block-sparse eager attention; about 25 minutes on 48 cores). GPU and CPU
forecasts agree to about 1 % of the 12 h forecast error ([docs/testing.md](docs/testing.md)). On the GPU, BB-POP
runs `--chunk` members together (default 4), at about 8 GB of GPU memory per member: about 40 GB for the default,
or use `--chunk 1` on a 16 GB GPU.

## Try the demo

```bash
uv run python -m bbdop.forecast --demo --out ./demo_fc
```

This downloads the BB-DOP checkpoint (about 1.1 GB) and the input frames for one init (about 130 MB) from Hugging Face,
then forecasts 24 h from 2026-08-07T00, when Typhoon Dolphin was near Okinawa; no observation stores or Arraylake
account are needed. It takes about 4 minutes on a 48-core CPU. Add `--steps 12` for 3 days, or
`--model bb-pop --members 4` for an ensemble (GPU recommended).

## Run a forecast

```bash
uv run python -m bbdop.forecast --model bb-dop --init 2025-07-01T00 --steps 40 --out ./fc
```

This writes `./fc/<product>.zarr`, one per forecast product. Each has dims `(member, time, latitude, longitude)` =
`(members, steps, 121, 240)`, one variable per channel, in physical units. Units and descriptions are in each
variable's attributes and in [`channels.yaml`](src/bbdop/channels.yaml). For an ensemble, use
`--model bb-pop --members 8`. Each frame is written as soon as it is decoded, so memory does not grow with lead
time; `--save-latents` also keeps the latent state (`latents.pt`) for point decodes later, at the cost of holding
it in memory. Two ways to get the observations:

- [Workflow 1](docs/workflows.md#1-stream-from-the-published-stores): stream from the published stores (the
  default; reads only the 4 frames each forecast needs).
- [Workflow 2](docs/workflows.md#2-copy-a-year-locally): copy a year of stores locally first, for many forecasts.

From Python, with point decodes:

```python
import numpy as np
from bbdop import checkpoint, forecast
from bbdop.data import ObservationSource

model = checkpoint.load("bb-pop")  # the released checkpoint (Hugging Face), or a path or URL
obs = ObservationSource()  # the published stores
forecast.write(model, obs, "2025-07-01T00", 8, "./fc", members=4)  # <product>.zarr, as the CLI writes

fc = forecast.run(model, obs, "2025-07-01T00", n_steps=8, members=4)  # keeps the latents, for point decodes
grids = fc.to_xarray()  # {product: xr.Dataset}, the same grids in memory
out = fc.decode("surface", lat=[40.01], lon=[-105.27], time=np.datetime64("2025-07-02T09:30"), SELV=[1.63])
out["TMDB"]  # (members, 1) temperature, K
```

See [docs/decode.md](docs/decode.md) for point decodes.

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

Forecast frames are decoded with a **neutral query**: each cell's observation at the frame time and the cell
centre, by a reference instrument (nadir view, a reference platform, station elevation from the model
orography). The details are in [`neutral.py`](src/bbdop/neutral.py).

BB-POP adds Gaussian noise vectors through conditional (FiLM) layer norms: one draw per member in the encoder, and
a fresh draw each processor step. Every (seed, init time, member) draws its own stream, so the noise differs across
members, inits and steps, and a forecast repeats exactly from its seed (`--seed`, default 0). BB-POP also learned
each channel's observation noise. It is off by default and can be added when scoring against observations
([docs/decode.md](docs/decode.md#observation-noise-bb-pop)).

## Documentation

- [docs/workflows.md](docs/workflows.md): running forecasts (streaming, local copy, outputs)
- [docs/decode.md](docs/decode.md): decoding at points
- [docs/testing.md](docs/testing.md): tests and the reference forecasts the release is checked against

## Checkpoints

`checkpoint.load("bb-pop")` and `--model bb-pop` download the checkpoints from the Hugging Face model repo
[`brightband/bb-pop`](https://huggingface.co/brightband/bb-pop), which holds both models and the demo inputs.

## License

The code is released under the [Apache License 2.0](LICENSE). The checkpoints are released separately, under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial).
