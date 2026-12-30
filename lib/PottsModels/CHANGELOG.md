# Changelog

All notable changes to PottsModels are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor release can
contain breaking changes, and this file lists them.

## [0.1.0] - Unreleased

This is the first version for Julia's General registry. The entries compare it with the
unregistered development versions `0.1.0-DEV`. The old names have no deprecation shims.

### Breaking

- PottsModels depends on PottsDynamics 0.5, the new name of the package `Potts` (#356).
- `akeeb_state` has no `pp` keyword. It returns only the cells of the slab. The probability is
  now the model parameter `pp`: give `:pp => 0.3` in the operating point, or use
  `remake(prob; p = [:pp => 0.3])` (#359).
- `AkeebInvasion` draws the initial clocks from the random stream of the problem. The clocks of
  a given seed change, and their distribution does not. Read clocks, rates and the cue from
  `prob.u0` (#359).
- Renamed helpers. A `*_layout` function returns a layout, and a `*_state` function returns an
  operating point (#271):

  | Before | Now |
  |:-- | :-- |
  | `fortuna_layout` | `fortuna_state` |
  | `fortuna_lattice` | `fortuna_dims` |
  | `merks2008_sprout` | `merks2008_sprout_layout` |
  | `merks2008_denovo` | `merks2008_denovo_layout` |
  | `Analysis.components` | `Analysis.contact_components` |

### Added

- Published models as `@potts_model` constructors: `GranerGlazier`, `WortelAct`,
  `MerksVasculogenesis`, `Merks2006`, `Merks2008`, `ShearedFoam`, `AkeebInvasion`,
  `FortunaMigration`, `OpenVTGrowingMonolayer`, `OpenVTReferenceMonolayer` and `OpenVTChain`.
- `PottsModels.Analysis`, the analysis functions of the reproductions.
- `DalCastelChemotaxis`, `dalcastel_dims` and `dalcastel_state`: the crawling cell in a
  chemical gradient of Dal-Castel et al. (2025), with a reproduction page and a pilot
  record. `PottsModels.Analysis` has its measures (experimental): `velocity_components`,
  `heading_histogram`, `directed_furth_mean_squared_displacement`, `directed_furth_fit`,
  `chemotactic_efficiency`, `velocity_autocorrelation`, `displacement_autocorrelation` and
  `displacement_histogram` (#116).
- `PersistentMotion`, a base model for `@extend`: each cell keeps a running mean of its
  centroid's motion and is driven along it (#216, #391).
- `Bauer2007`, the model of sprouting angiogenesis of Bauer, Jackson and Jiang (2007), with
  `bauer2007_dims`, `bauer2007_state` and the experimental `bauer2007_observables`.
  Provisional: the sprouts are shorter and wider than in the paper (#410).
- `Bauer2009`, sprouting angiogenesis on a fibrous matrix (Bauer, Jackson & Jiang 2009), with
  `bauer2009_state`, `bauer2009_dims`, `bauer2009_fibers`, `bauer2009_cords`,
  `bauer2009_observables` (experimental) and its reproduction page. Provisional: 10 of 38
  checks pass, and the matrix does not steer the sprout as in the paper (#420).
- `StarrussMyxobacteria`, the segmented-rod model of gliding myxobacteria of Starruß et al.
  (2007), with `starruss_state`, `starruss_rod_state`, `starruss_dims`, and its reproduction
  page. Provisional: 2 of 10 single-rod checks pass, and the cluster runs are a pilot (#113).
- `PottsModels.Analysis`: `rod_segments`, `rod_centroids`, `rod_shape`, `rod_directions`,
  `aligned_clusters`, `largest_cluster_fraction`, `cluster_size_distribution`,
  `orientational_order`, `rod_motion`, `track_speed`, `motion_efficiency`, `relaxation_fit`,
  `split_segments`, `steepest_rise` (#113).
- `JafariTumorAngiogenesis`, the 2D model of tumor growth and angiogenesis of Jafari Nivlouei
  et al. (2021), with `jafari_dims`, `jafari_state`, and the experimental `jafari_phenotype`.
  Provisional: short pilot runs only, and half of the checks fail.
- `Jiang2005`, the 3D model of an avascular tumor spheroid of Jiang et al. (2005), with
  `jiang_dims`, `jiang_state` and its reproduction page. Provisional: with the printed
  parameters 8 of 25 checks pass, no necrotic core forms at 0.08 mM oxygen and 5.5 mM
  glucose, and volume checks, not proteins, stop the cells.
- `SeifertVesicle` (experimental), the two-dimensional vesicle with a bending energy of
  Seifert (1991), free or on a sticky wall, with `seifert_dims`, `seifert_state`,
  `seifert_reduced_area`, the exact shapes and spectra `seifert_shape` and
  `seifert_fluctuations`, and the experimental measurements `seifert_observables`,
  `seifert_contour`, `seifert_contact_curvature` and `seifert_spectrum` (#421).
- `Mulberry2020`, the model of self-organized cell layers of Mulberry and Edelstein-Keshet
  (2020), with the circuits of the authors' three Morpheus files, as rate equations or as
  jumps between whole numbers of molecules, `mulberry2020_state` and the experimental
  `mulberry2020_observables`. The equations and the parameters agree with the files. They
  agree with the paper too, with two exceptions, where the model follows the files: the
  medium counts in the mean over the neighbors, and the clock is 1000 MCS per hour (the
  paper's text has 10 000).
- Support for Julia 1.12, beside 1.13 (#351).

[0.1.0]: https://github.com/PraneethMerugu/PottsDynamics.jl/releases/tag/PottsModels-v0.1.0
