# Decoding at points

The decoders never need the grid. Each product's decoder is a small MLP on two things: the latent state sampled
at a point and interpolated to its valid time, and that product's **query metadata**. So a forecast can be decoded
at any point and time between the init and the last step:

```python
fc = forecast.run(model, obs, "2025-07-01T00", n_steps=8)  # or Forecast.load("fc/latents.pt", model)
out = fc.decode("surface", lat=lats, lon=lons, time=times, SELV=elev_km)
out["TMDB"].shape  # (members, N)
```

- `lat`, `lon`: degrees, arrays of N points (any longitude convention).
- `time`: `datetime64`, one value or N values, within init + 3 h … init + 6 h × steps. Earlier times fall in the
  init frame's own observation window, which the forecast does not predict, so they raise an error.
- Returns `{channel: (members, N)}` in physical units. `members=[0, 3]` decodes a subset.

## Query metadata

Keyword arguments set query channels, in the store's raw units:

- `SELV` is station elevation in km.
- Angles are given as sin / cos pairs.
- Flags are 0 / 1.

A misspelled or unknown keyword raises `KeyError`, which lists the channels that product takes and their units.

The query channels' names and units are in [`channels.yaml`](../src/bbdop/channels.yaml) and in
`bbdop.decode.query_names(model, product)`. Anything not given comes from somewhere else:

- **Report time and position** are always filled from the point itself: its time within the frame window, and its
  offset from the cell centre.
- **Other channels** take the neutral query when `neutral=True` (the default). The full table is in
  [`neutral.py`](../src/bbdop/neutral.py). Examples:
  - satellites: nadir view, the true solar geometry, a reference platform
  - stations and sondes: model orography for `SELV`
  - GNSS-RO: COSMIC-2 (UCAR), line of sight north
  - aircraft: each layer's centre
- **Otherwise**, a channel takes the training mean.

## Grouped products

Some products hold several groups. `group=` decodes one of them:

| product | groups |
|---|---|
| `aircraft` | pressure layers, `L250` = 250 hPa |
| `amv` | bands, e.g. `IR` |
| `marine` | `SHIP`, `BUOY` |
| `gnssro_per_level` | heights, `Z050` = 5.0 km |

Without `group=`, every group is decoded at the query time.

## Radiosondes

`upper` holds whole soundings: every pressure level's channels at the launch point. Each level's drift (its time
and position relative to the launch, `relative_*_P<pa>`) is a query channel. The neutral query sets it to 0, so the
result is a vertical sounding at the point and time. Pass `relative_latitude_P25000=...` and so on (in
channels.yaml's units: grid cells for position, 6 h windows for time) to place a level where a real balloon was.

## Observation noise (BB-POP)

BB-POP also learned how noisy a single report is: one sigma per channel, stored in the checkpoint
(`model.obs_noise`, in normalised units). Adding white noise of that sigma divided by √n, where n is the number
of reports combined into the value, gives each member the scatter a real report would show. It is off by default:
the gridded forecast and point decodes are the noise-free decoder output.

Turn it on when scoring an ensemble against observations, so that the spread includes measurement noise:

```python
out = fc.decode("upper", lat=lats, lon=lons, time=times, obs_noise=True)  # each point one report
out = fc.decode("surface", lat=lats, lon=lons, time=times, obs_noise=True, n_reports=n)  # n reports combined
grids = fc.to_xarray(obs_noise=True)  # one report per cell
```

From the command line, `--obs-noise` writes the gridded forecast with it (one report per cell).

- `n_reports` is a scalar, or an array of N (points) or (H, W) (grid). Values below 1 count as 1.
- The draws are independent in every init, lead, product, channel, point (or cell) and member. They are fixed by
  `noise_seed`, which defaults to the forecast's seed. A point decode's draws also depend on the query itself (product, positions,
  times): the same call returns the same values, any other query draws afresh, and a channel's noise at a point is
  the same whether or not you pass `group`.
- Per report, sigma is a few percent of a channel's 12 h forecast error at the median, and up to about a quarter.
- BB-DOP has no observation noise. Asking for it raises `ValueError`.
