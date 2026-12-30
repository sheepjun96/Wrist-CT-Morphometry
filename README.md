# Wrist CT Morphometry

Python tools for measuring wrist bone morphology in 3D Slicer. The framework combines CT volumes, segmentation masks, and surface meshes with automatic landmark proposals and interactive review.

## Features

- Display the original CT, radius and ulna meshes, landmarks, and measurement planes in a shared coordinate system.
- Estimate a longitudinal axis from native image-plane centroids using RANSAC and a sliding 10 mm window.
- Review alternative landmark proposals or move selected points along the corresponding bone surface.
- Save confirmed measurements, landmark coordinates, axis information, and review status. Resume a session or edit either of two independent measurement rounds.

## Measurements

The framework measures 3D ulnar variance (UV) and ulnar-head-referenced radial height (RH).

| Landmark | Definition |
| --- | --- |
| U | Most distal point of the ulnar head articular region, excluding the ulnar styloid |
| R | Distal boundary of the radial sigmoid notch |
| S | Tip of the radial styloid |

For a unit axis **a** directed from proximal to distal:

```text
UV = dot(U - R, a)
RH = dot(S - U, a)
```

These are signed projection distances in millimetres. RH uses the ulnar head as its reference, rather than the sigmoid-notch point.

The default axis is estimated from the radius. Each 10 mm window is compared with the full centre-curve reference axis in both sagittal and coronal planes. Automatic selection searches thresholds of 0.5°, 1°, 1.5°, and 2°, then uses the full centre curve if no window qualifies. Ulnar-axis estimates and the native image K direction are available as explicitly selected alternatives. The selected reference is recorded in the output.

## Requirements

- 3D Slicer with its Python environment, NumPy, SciPy, and VTK. The scripts have been run with Slicer 5.12.3.
- CT and integer-label segmentation volumes in NIfTI format, with matching image grids.
- Triangular radius and ulna meshes in VTP format, expressed in the same physical RAS coordinates. Each VTP must contain a field-data string named `SPACE` with the value `RAS`.

Segmentation and measurement-mesh preparation are external steps. This repository does not include an automatic bone segmentation model. Interface labels currently use Korean.

## Input preparation

Create a local copy of `examples/cases.example.json` and replace its placeholder paths, subject identifiers, and label values. Specify the side, position, and optional group label explicitly. Use pseudonymous identifiers, without names or clinical record numbers.

`carpal_label_values` identifies the segmented carpal region used to orient the axis toward the distal end. Paths are resolved relative to the configuration file.

In the **3D Slicer Python console**:

```python
from pathlib import Path
import sys

repo = Path(r"C:\path\to\wrist-ct-morphometry")
sys.path.insert(0, str(repo))
from prepare_manifest import build

build(repo / "cases.local.json", repo / "input_manifest.json")
```

This checks the input files and writes a local manifest containing file hashes, image geometry, mesh references, and case mappings. It does not modify the supplied CT, segmentation, or meshes.

## Review and export

Start the viewer from the same Slicer console:

```python
import runpy
runpy.run_path(str(repo / "run_review.py"), run_name="__main__")
```

Select a measurement round when prompted. For each case, inspect the axis, U/R/S points, three parallel planes, and projected UV/RH lines. Compare the proposals with the CT, select another proposal, or move a point on its bone surface. Confirm the landmarks and axis, then save the case. Incomplete or failed reviews retain their coordinates while leaving measurement fields empty.

Local outputs include a compact CSV, a SQLite review history, and Slicer Markups JSON files in world RAS coordinates. The output records the axis method and fitting interval so that alternative reference axes remain distinguishable.

## Data handling

The repository contains source code and a placeholder configuration only. CT volumes, masks, meshes, local manifests, measurements, screenshots, logs, and backups are excluded from version control by an explicit file allowlist. Keep local data and generated results outside the published source files.

Automatic landmarks and axis proposals require anatomical review before acceptance.
