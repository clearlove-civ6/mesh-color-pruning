# Footprint-Aware Pruning of Mesh Colors beneath Vector Overlays

**Yongqi Luo · Jimei University** &nbsp; · &nbsp; [Project](https://github.com/clearlove-civ6/mesh-color-pruning) &nbsp; · &nbsp; [Releases](https://github.com/clearlove-civ6/mesh-color-pruning/releases) &nbsp; · &nbsp; [MIT + NO CLAUDE (MITNC-1.0)](LICENSE)

How much background color can a triangular mesh discard beneath a vector label? The encoder groups samples by pixel and by leaf, then chooses subdivisions subject to a split cap. The reference implementation compares the two-start pointwise and grouped updates with the same starting cuts.

## Choose a download

| File | What it contains | How to start |
| --- | --- | --- |
| **Mimino-source.zip** | Python experiments, PLY samples, numerical results, offline page source and Windows viewer source | Extract, then follow the Python commands below. No game or GPU is needed for the eight procedural charts. |
| **Mimino-win-x64.zip** | Windows application, two sets of model inputs, six synchronized comparison captures, the article and an offline results page | When the authorized package is available, extract the entire folder. Open `Results.html` or run `MiminoComparison.exe`. The default pair is B+C. Select A+B+C to compare all three. |

The Windows package contains restricted third-party components. Its distribution is separate from the source archive and is subject to permission. The source archive and GitHub's automatic source snapshot do not contain the character, a viewer binary or any character screenshots.

## What the measurements show

At 682 splits on eight generated fields, the grouped method lowers mean evaluation error by **2.61%**. The garment result below uses 2,730 splits and two initializations for each method. The maps show pointwise error minus grouped error. Teal marks a decrease in error and orange an increase. The color scale saturates at ±0.002. The percentages describe each view separately.

| 1 × 2 | 2 × 1 | 2 × 4 | 4 × 2 | 4 × 8 |
|:---:|:---:|:---:|:---:|:---:|
| ![View 1](Plots/view-1.png) | ![View 2](Plots/view-2.png) | ![View 3](Plots/view-3.png) | ![View 4](Plots/view-4.png) | ![View 5](Plots/view-5.png) |
| +10.82% | +0.33% | +1.97% | −4.33% | +9.68% |

The mean garment error decreases by **0.29%**, while the compressed body grows by **331 bytes**. The 4 × 2 case has the largest baseline error. The reported mean improvement uses the ratio of mean errors. See [view data](Plots/views.csv) and [the full table](reference/badge.csv).

The live viewer shows full models before the paper's pruning experiment. The character and weapon GLBs occupy 48,749,116 bytes. The corresponding unpruned VPCs occupy 4,319,816 bytes. The representation, shader and codec all change. This is a file comparison, not an estimate of GPU speed or the isolated benefit of pruning.

## Build the viewer or inspect the results

See [the viewer build guide](viewer/README.md). Rebuilding the Windows host requires the matching Windows archive for pinned dependencies and six models. The script reads the original executable as a resource container, checks its digest and compiles the C# host locally. The upstream character production pipeline and third-party source distributions are outside this package.

With the two folders side by side, use these commands from the extracted source root.

```powershell
.\viewer\build.ps1 -ReleaseDir ..\Mimino-win-x64
.\viewer\dist\MiminoComparison.exe --view=ABC
```

The [offline results page](presentation/Results.html) shows the numerical results. To reproduce the full gallery, rename [Gallery.template.html](presentation/Gallery.template.html) to Results.html and place it beside the authorized Windows package's `Screenshots` and `Plots` folders. The gallery requires no server. Its six captures use the same camera within each pair. The portrait and lettering are manually assisted reconstructions. The executable needs Windows x64, WebView2 and a compatible graphics driver.

## Reproduce the experiments

The experiments are independent of the Windows build. The optional garment computation requires the exact `Body.vpc` described below.


### Environment

The reference environment used 64-bit CPython 3.12.9 and NumPy 2.2.6 on Windows. Open a terminal in the directory containing this README. Use a clean environment and leave Python assertions enabled.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
.\.venv\Scripts\python.exe check.py
```

On Linux or macOS use `python3 -m venv .venv` and `.venv/bin/python` for the remaining commands. These platforms have not been tested. The scripts write only to `results/` inside the checkout and read the archived numerical references from `reference/` during checking. No random seeds are needed.

Expected results include 83,521 bound checks and 3,179 budget optima. The checker compares 240 chart, 30 summary, 10 control and 72 exhaustive-search rows. It checks that the three mesh files have positive face areas, consistent indices and unit total area. Integer and label columns must match. Floating-point tolerance is 1e-10 absolute or 1e-8 relative. If cuts differ on another platform, compare CPU math libraries, versions and exact ties before interpreting differences.

## Open the model examples

Download these three files together or inspect them individually in a PLY viewer with vertex colors enabled. The names match the top row of Figure 1.

| Model | Triangles | Meaning |
| --- | ---: | --- |
| [Tiles-full.ply](results/models/Tiles-full.ply) | 8,192 | Full depth-six color field |
| [Tiles-point.ply](results/models/Tiles-point.ply) | 2,048 | Pointwise initialization, cap 682 |
| [Tiles-grouped.ply](results/models/Tiles-grouped.ply) | 2,048 | Two-start grouped output, cap 682 |

The PLYs are planar models of the background color fields. Positions are (u,v,0) and attributes are linear RGB bytes. Each triangle carries its own corners. View from +Z with lighting disabled. The plots put the low-v row at the top. A viewer may flip the image or assume sRGB. The overlay response, quadrature and hierarchical encoding live in the scripts. PLY file sizes play no part in the storage experiment. These generated examples contain no game assets.

## Map the files to the paper

- `prune.py` defines the forest, shifted costs, dynamic program and updates. `charts.py` specifies the eight signals, masks and lattice offsets. `reproduce.py` runs the comparisons. `small.py` enumerates all depth-two cuts.
- `reference/small.csv` gives the true minimum and four estimates on eight charts at nine caps. The Weave row at cap 4 illustrates a fixed point away from the minimum.
- Table 1 uses `charts.csv`. For each chart and cap, compute 100 × (1 − select.test / point.test). Table 2 uses `summary.csv`. Multiply `mean_fit` and `mean_test` by 1,000,000. The column `change_percent` is 100 × (1 − mean test of select / mean test of the row). The matching two-start comparison uses the `pdual` row. Expected values rounded to two decimals are 0.04, 0.73 and 2.61 percent. The `dense` column in `charts.csv` is the sensitivity check at four times the evaluation sample count.
- `control.csv` turns off the overlay on Weave. `test1` through `test4` follow the rectangular boxes in the paper. `mean_splits` is the mean number of retained splits on a lookup path. It is not a timing measurement.
- Figure 1 uses the Tiles and Grooves files in `results/panels/`, generated by `panels.py`. Columns are `base`, `h`, `point`, `select` and `change`. The last column uses the first rectangular view. Optional `delta` maps give the sign of the change in depth. `export_model.py` writes the three PLYs.
- For offline encoder timings run `python encoder_time.py` in the environment. The script writes `results/local_time.csv`. Machine-specific published trials are in `reference/encoder_time.csv`. Compare fitted scores before comparing wall times. It times one chart on the CPU and does not measure real-time texture sampling or FPS.
- Table 3 uses `reference/badge.csv`. Multiply `test` by 1,000,000. `body_bytes` is the complete recompressed file length. The five view columns follow the order given in the article.

| Method ID | Initialization and update |
| --- | --- |
| uniform | Uniform cut |
| blind, blind3 | Grouped initialization with identity response, before and after up to three blind updates |
| point, point3 | Pointwise initialization, before and after up to three pointwise updates |
| group, group3 | Grouped initialization, before and after up to three grouped updates |
| restart | Pointwise initialization followed by grouped updates |
| pdual | Both starts with pointwise updates and selection on fitting error |
| select | Both starts with grouped updates and selection on fitting error |

## Optional garment experiment

This archive does not contain the character or viewer. Only a lawful local copy of the exact `Body.vpc` used in the paper can regenerate the garment measurements. The source is a custom conversion of the Mimino body, not a generic game installation file. Input size is 3,315,072 bytes. SHA-256 is `e1df62580c9ca4202c65ec5bcecee67030688d7f3a4a0ef4250a36e76a4b3a4a`. The program rejects other versions. With the environment above, run

```powershell
.\.venv\Scripts\python.exe reproduce.py --only-body --body "D:\local-data\Body.vpc"
.\.venv\Scripts\python.exe check.py --badge
```

The garment calculation reconstructs the two trees and re-encodes the whole body in memory. It writes 30 numerical rows to `results/badge.csv`. It never exports a character model. The full input must recompress byte for byte with the local LZMA1 implementation. If that assertion fails, report the Python and liblzma versions and do not compare compressed lengths.

### Five-view diagnostic

With the same input and environment, use the following additional command.

```powershell
.\.venv\Scripts\python.exe badge_panels.py --body "D:\local-data\Body.vpc"
```

This recomputes both selected cuts, verifies ten per-view values against the reference rows, and regenerates `results/badge-panels/views.csv` and five lossless maps. Their names follow the order of the five evaluation views in the paper. Positive means lower error for the grouped update. The input is only read. No character mesh is written.

## Scope and attribution

OpenAI Codex (GPT-6) assisted with the research design, programming, analysis and manuscript. The error maps and procedural panels come directly from the numerical arrays. No game assets, proprietary viewer, third-party research PDFs, personal data or secret keys are required for the main experiment. No license to third-party assets is granted by this archive.

## License

The original research code, generated PLY samples and accompanying measurements are provided under [MITNC-1.0](LICENSE). See [viewer notices](viewer/THIRD_PARTY_NOTICES.txt) and [vendor files](viewer/vendor/) for separate terms. No permission to redistribute third-party character assets, screenshots, embedded libraries or other external resources is granted here.
