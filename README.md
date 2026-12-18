# tickyticker

`tickyticker` identifies charge-resolved isotope evidence in Bruker timsTOF
MS1 data and maps it in m/z × inverse-ion-mobility (1/K0) space.

It processes `.d` directories one MS1 frame at a time with OpenTIMS, NumPy,
and Numba. Raw data are never modified.

## Installation

```bash
python -m pip install -e .
# Add PNG plot support:
python -m pip install -e ".[dev]"
```

The split-line TIC pass needs `OpenTIMS.sum_intensity_in_tof_ranges`, which is
not in an opentimspy release yet; `pyproject.toml` takes opentimspy from the
opentims commit that merged it (opentims PR #50) until 1.3.0 is released. pip builds it
from source, so installing needs a C++ compiler and the Python headers (on
Debian/Ubuntu: `clang` or `g++`, and `python3-dev`).

## Charge-region analysis

```bash
charge-regions data/G260811_092_Slot2-1_1_24990.d \
  --output-dir results/hela_092
```

The command bins each scan onto a 1/12 Da intermediate grid, detects strictly
decreasing isotope continuations for charges 1, 2, and 3, then adds precursor
intensity to an exclusive 3D tensor:

```text
(charge, 1/K0 bin, m/z bin)
```

Charge 3 is tested first, followed by charge 2 and charge 1. The final m/z
bin width defaults to 10 Da (`--mz-bin-width`); the default map has 100 equal
1/K0 bins. Events below `--min-intensity` (default: 30) do not enter the map
or charge evidence.

The command also fits a separator line from robust dominant 1+ and 2+ axes in
the configurable border m/z interval (default: 350–1200). Its intercept and
slope are stored in `charge_border_line.json`.

Main options:

```bash
charge-regions --help
```

Useful controls include `--threads` (default: 3), `--frame-stride`,
`--scans-per-mobility-bin`, `--min-intensity`, `--border-mz-left`, and
`--border-mz-right`.

### Python API

Call `analyse()` without an output directory to receive the complete numerical
result in memory without writing NPZ, JSON, or PNG files:

```python
from tickyticker.charge_regions import analyse

result = analyse("data/sample.d", progress=print)
print(result.intensities.shape)
print(result.line_data["line"])
```

The returned `ChargeRegionResult` also contains the raw-event histogram,
coordinate edges, sampled-scan counts, fitted-border arrays, runtime, and
effective thread count. Passing `output_dir` retains the archival CLI behavior
and writes the complete standard artifact set in addition to returning the
result.

## Split-line TIC pass

Use the line JSON from a completed charge-region run to revisit the raw MS1
events and sum event intensity below and on/above the fitted line:

```bash
below-line-tic data/G260811_092_Slot2-1_1_24990.d \
  --line-json results/hela_092/charge_border_line.json \
  --output results/hela_092/below_line_tic.json \
  --min-intensity 30
```

This second pass turns the line into a TOF range per scan (using the
first-frame calibrated m/z-to-TOF conversion) and lets opentimspy decompress
and sum the frames in C++ threads, without storing any peaks
(`OpenTIMS.sum_intensity_in_tof_ranges`). `--worker-processes` sets how many
threads (default 12); `--threads` is accepted but no longer used. The raw TIC
of each frame counts every peak in the m/z window, while the below/above sums
count only peaks of at least `--min-intensity`. `below_line_tic.json` records both TIC totals,
the intensity threshold, line intercept and slope, m/z range, frame stride,
thread count, visited MS1 frames, and runtime. Python callers can avoid the
JSON round trip and call `analyse_line_tic()` directly for a `LineTicResult`.

## Outputs

`charge-regions` writes these files into the output directory:

- `charge_region_maps.npz` — charge-resolved intensity tensor and coordinate edges.
- `charge_region_intensities.png` — one heatmap per charge.
- `dominant_charge_map.png` — charge with the greatest intensity in each map box.
- `charge_border.png` — fitted charge-border view over total MS1 intensity.
- `charge_border_line.json` — fitted line parameters for `below-line-tic`.
- `raw_event_intensity_distribution.png` — log-scale raw-event intensity histogram.

The `.npz` contains `intensities`, `all_ms1_intensities`, `charges`,
`mz_edges`, `mobility_edges`, and `sampled_scans_per_mobility_bin`, together
with fitting metadata and exact run parameters.

## License

MIT. See [LICENSE](LICENSE).
