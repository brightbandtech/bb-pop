# Running forecasts

Every forecast needs three things:

- a **checkpoint**: `--model bb-dop` or `--model bb-pop` downloads the released one from Hugging Face; `--weights`
  points elsewhere (below), and `--model <path or URL>` takes any checkpoint file
- an **init time**: 00, 06, 12 or 18 UTC
- the **observation stores**: one zarr v3 group per product, 6-hourly frames on the 1.5° grid

The published stores are the Arraylake repo `brightband/bb-dop-inputs` at tag `v1`, one group per product (the keys
of [`channels.yaml`](../src/bbdop/channels.yaml)). They are the default source, and reading them needs an Earthmover
account: run `uv run arraylake auth login` once. They currently hold frames 2024-12-31T06 … 2026-10-01T00, so inits
2025-01-01T00 … 2026-10-01T00; a forecast reads frames init − 18 h … init of every input product, and an init
outside the stores stops with an error giving their range.

`--obs-root` (or `BBDOP_OBS`) reads from elsewhere:

- a local copy (workflow 2) or a gs:// prefix: `<root>/<product>.zarr`. `gs://` is read with Google default
  credentials (`gcloud auth application-default login`);
- another Arraylake repo or version: `arraylake://<org>/<repo>[@<tag, branch or snapshot>]`, groups `<product>`.

`arraylake://…` is bbdop's own shorthand, not an Earthmover URI: bbdop opens the repo with the Arraylake client at
that tag, branch or snapshot (default: branch `main`) and reads the group `<product>`.

`--stores stores.yaml` maps product names to stores one by one, when they are not all under one root:

```yaml
upper: arraylake://brightband/bb-dop-inputs@v1/upper
surface: /data/obs/surface.zarr
```

## 1. Stream from the published stores

This is the default. Each forecast reads only its 4 input frames, about 35 MB, straight from the stores:

```bash
uv run python -m bbdop.forecast --model bb-dop --init 2025-07-01T00 --steps 40 --out ./fc_20250701T00
```

The checkpoints come from the Hugging Face model repo `bbdop.checkpoint.HF_REPO` at revision `HF_REVISION`
(`BBDOP_HF_REPO`, `BBDOP_HF_REVISION` override them) and are kept in the Hugging Face cache (`HF_HOME`). A private
repo needs `hf auth login`. `--weights` (or `BBDOP_WEIGHTS`) reads `<weights>/bb-dop.pt` from elsewhere: a directory,
a gs:// or https:// prefix, or `hf://<org>/<repo>[@<revision>]`; `--model gs://<bucket>/<path>/checkpoint.pt` takes
one file. gs:// and https:// checkpoints are downloaded into `BBDOP_CACHE` (default `~/.cache/bbdop`) and downloaded
again only when the remote file changes (compared at most once a day; `fetch(url, refresh=True)` forces it).

Options:

| option | default | |
|---|---|---|
| `--steps` | 40 | 6 h steps (40 = 10 days) |
| `--members`, `--seed` | 1, 0 | ensemble members (BB-POP); member `m` of seed `s` is the same in every run |
| `--products` | every forecast product | comma-separated, e.g. `upper,surface` |
| `--device` | `cuda` if available | |
| `--precision` | bf16 on CUDA, fp32 on CPU | as the models were trained and tested |
| `--chunk` | 4 | members run together (GPU memory: about 8 GB per member in the chunk) |
| `--save-latents` | off | also write `latents.pt` for point decodes later (`Forecast.load`); keeps every latent in memory (about 28 MB per member and step in bf16) |

Outputs are written to `<out>/<product>.zarr`, one per forecast product:

- dims `(member, time, latitude, longitude)`, chunked one frame per chunk: `(all members, 1, latitude, longitude)`
- `time` holds the valid times init + 6 h … init + 6 h × steps
- `latitude` runs 90 … −90, `longitude` runs 0 … 358.5
- one float32 variable per channel, in physical units, with `units` and `long_name` attributes

Each frame is the forecast of that product's observation at the frame time and the cell centre, by the
reference instrument (the "neutral query"; see [decode.md](decode.md) for other times, points and instruments).
`gnssro` is not written: its decoder is not trained. RO refractivity is in `gnssro_per_level`.

## 2. Copy a year locally

For many forecasts (a year of inits, scoring, repeated runs), copy the stores first:

```bash
uv run python -m bbdop.copy --model bb-dop --year 2025 --out /data/obs
```

This copies what forecasts from every 2025 init read: frames 2024-12-31T06 … 2025-12-31T18 of every input product
(about 12 GB). For any other range of inits, use `--start` / `--end`. Only the arrays the model reads are copied. The
local stores keep the source's shape, chunking and attributes, and record the frames they hold: a forecast that
needs a frame outside them stops with an error rather than reading it as "no observations". An interrupted copy can be re-run: finished arrays are skipped. Then run the forecasts from the copy:

```bash
for init in 2025-01-01T00 2025-01-01T12 2025-01-02T00; do
    uv run python -m bbdop.forecast --model bb-dop --init $init --steps 40 \
        --out ./fc/$init --obs-root /data/obs
done
```

For many inits, load the model once from Python instead:

```python
from bbdop import checkpoint, forecast
from bbdop.data import ObservationSource

model = checkpoint.load("bb-dop")
obs = ObservationSource("/data/obs")
for init in ["2025-01-01T00", "2025-01-01T12"]:
    forecast.write(model, obs, init, 40, f"./fc/{init}", products=["upper", "surface"])  # <product>.zarr
```

## What a forecast does with the observations

The model sees the observations exactly as in training:

- **Quality-control masks.** Each checkpoint lists them in its `inputs.qc_masks`. For example, AMSU-A channels 4
  and 8 from Metop-C after 2024-07-01, and channel 6 from NOAA-15, are treated as missing.
- **Bad frames** (`inputs.bad_frames`) are dropped whole.
- **Radiosonde level positions.** Each level's drift metadata (time, latitude, longitude) becomes its offset from
  the cell's launch values.
- **Normalisation.** Values are standardised with the training statistics, clipped, and rounded to float16.
- **Never input.** `gnssro_per_level` is a forecast product, never an input.
