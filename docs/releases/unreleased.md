## Unreleased (changes since v4.0.0)

Add to this file as changes land on `main`; rename it to `vX.Y.Z.md` at the next release.

### Pipeline

- **`synthetic_image.neighbors`** (default `null`): adds other small galaxies to each scene in
  step 04, through the new `mejiro.neighbors` module. `satellites` draws satellites of the lens
  galaxy, whose number follows from its halo mass and whose colors are close to its own. `field`
  draws galaxies along the line of sight from the step 01a tables. A config can also name a class
  of your own. Neighbors have light but no mass, so ones that should distort the arcs are left out
  (`synthetic_image.neighbors_max_shear`, default `0.05`). Each system's are listed in
  `04/neighbors_<name>.ecsv`. `SyntheticImage` takes them as `neighbors`. See the new
  [Neighbors](https://mejiro.readthedocs.io/en/latest/mejiro/neighbors.html) page.
- **`exposure.usecrds`** (default `false`): set it to `true` and `_05_romanisim.py` takes
  romanisim's detector model from CRDS reference files (dark, flat, gain, read noise,
  linearity, saturation, IPC, distortion and the MA table) instead of romanisim's built-in
  defaults. The exposure time then comes from the CRDS MA table (and romanisim's read time is
  set to the table's frame time, without which romanisim 0.14 scales every L2 slope by their
  ratio), the lenses get the detector's relative QE, and `--level l3` places them with the
  CRDS-distortion WCS. Needs `CRDS_PATH` and
  `CRDS_SERVER_URL`. The reference files are downloaded before the batches start, and the
  context used is written to `05_romanisim/crds_context.txt` and to the HDF5 dataset's new
  `crds_context` attribute.
- `_05_romanisim.py --level l2` now writes `exposure_time.txt` as well, and `calculate_snrs.py`
  and `_06_h5_export.py` read the L2 exposure time from it. Earlier L2 runs, which don't have
  the file, still work.

### Bug fixes

- `_05_romanisim.py` no longer wraps light around a tile when it shifts an oversampled image to its
  sub-pixel position. A galaxy cut by a tile's edge would have left a ghost on the opposite edge.
  A lens alone barely reaches the edges, so existing datasets change very little.
- `make_substructure_csv.py` now takes the config with `--config` (and an optional `--data_dir`), like the other pipeline scripts. Before, it always read a hardcoded config from the repository's old `projects/` directory, which no longer exists.

### Dependencies

- The `roman` extra now requires `asdf-astropy>=0.11.0`. Older versions can't read the
  transforms in current CRDS reference files, so romanisim couldn't build the distortion WCS
  from them.

### Packaging and documentation

- New page: [Running on the Roman Research Nexus](https://mejiro.readthedocs.io/en/latest/usage/roman_research_nexus.html),
  covering installing `mejiro` in its own Nexus kernel, using the Nexus's CRDS cache and STPSF
  data, running the tests (including `pytest --run-crds`, which checks the CRDS setup), and
  injecting lenses into the SOC's HLWAS simulations.
