"""
    PottsModels.Analysis

Analysis of saved states and solutions: plain Julia that runs on σ arrays and
profiles after a simulation, never inside a Monte Carlo step.

- Peaks of a 1-D profile: [`find_peaks`](@ref), [`peak_prominences`](@ref),
  [`peak_widths`](@ref) (a port of SciPy 1.7's `scipy.signal` functions) and
  [`merge_peaks`](@ref).
- Profiles and areas: [`column_tops`](@ref), [`trapezoid_integral`](@ref).
- Cell adjacency: [`cell_graph`](@ref), [`reachable`](@ref), [`contact_components`](@ref),
  [`centroids`](@ref) (with periodic axes).
- Chains and relaxation curves: [`chain_centroids`](@ref), [`chain_width`](@ref),
  [`crossing_time`](@ref), [`relaxation_mse`](@ref).
- Two-sample comparison of per-seed values: [`welch_test`](@ref),
  [`welch_test_table`](@ref).
- Point clouds: [`concave_hull`](@ref) (the OpenVT benchmark's Graham scan + concaveman).
- Edge guard: [`near_edge`](@ref).
- Foam observables (Jiang et al. 1999): [`stored_energy`](@ref) (φ, Eq. 8),
  [`side_counts`](@ref), [`topology_distribution`](@ref), [`central_moment`](@ref),
  [`topology_moments`](@ref), T1 detection with [`contact_changes`](@ref) and
  [`t1_events`](@ref), spectra with [`power_spectrum`](@ref) (Eq. 9) and
  [`spectral_exponent`](@ref), [`mean_t1`](@ref) (N̄) and [`yield_strain`](@ref).
- Motility (Fortuna et al. 2020): [`unwrap_track`](@ref),
  [`mean_squared_displacement`](@ref), the modified Fürth model
  [`furth_mean_squared_displacement`](@ref), its fits [`furth_fit`](@ref) and
  [`natural_units`](@ref).
- Skeletons of 2D masks: [`skeletonize`](@ref), [`skeleton_graph`](@ref) and
  [`skeleton_counts`](@ref) (tips, junctions, branches, loops).
- Clusters: percolation with [`spanning_cluster`](@ref) and [`percolates`](@ref), and the
  graph of a pairwise predicate [`pair_graph`](@ref) (clusters by
  [`contact_components`](@ref)).
- Sprouts: [`sprout_length`](@ref), [`width_profile`](@ref), [`sprout_thickness`](@ref).
- Lineage trees from birth records or a solution's division log: [`lineage`](@ref),
  [`clone_sizes`](@ref).
- Polarization (Thomas et al. 2022): the MSD slope [`furth_exponent`](@ref), its maximum
  [`optimal_interval`](@ref), the fit-free [`max_slope_interval`](@ref),
  [`mean_velocity`](@ref) and [`polarization_statistics`](@ref) (ξ, ε, σθ, u_∥).
- Directed migration (Dal-Castel et al. 2025): [`velocity_components`](@ref) (V_∥, V_⊥ and
  the drift speed), [`heading_histogram`](@ref), the MSD with a terminal ballistic regime
  [`directed_furth_mean_squared_displacement`](@ref) and its fit
  [`directed_furth_fit`](@ref), [`chemotactic_efficiency`](@ref),
  [`velocity_autocorrelation`](@ref), [`displacement_autocorrelation`](@ref) and
  [`displacement_histogram`](@ref).
- Self-propelled rods (Starruß et al. 2007): [`rod_segments`](@ref),
  [`rod_centroids`](@ref), [`rod_shape`](@ref) (length and bending),
  [`rod_directions`](@ref) (Eq 9), the clusters [`aligned_clusters`](@ref) (Eqs 11 and 12)
  with [`largest_cluster_fraction`](@ref) (Ψ) and [`cluster_size_distribution`](@ref),
  [`orientational_order`](@ref), [`rod_motion`](@ref), [`track_speed`](@ref),
  [`motion_efficiency`](@ref), [`relaxation_fit`](@ref), [`steepest_rise`](@ref) and
  [`split_segments`](@ref).

Indices are 1-based throughout; cell numbers are the values of σ (0 is the medium).
"""
module Analysis

using FFTW: R2HC, r2r
using LinearAlgebra: qr
using PottsDynamics: Closed, Lattice, NeighborOrder, Periodic, PottsSolution, VonNeumann,
    contact_graph, contact_neighbors, division_log, embed, menger_curvature, relation

export find_peaks, peak_prominences, peak_widths, merge_peaks, column_tops,
    trapezoid_integral, cell_graph, reachable,
    contact_components, centroids, chain_centroids, chain_width, crossing_time,
    relaxation_mse, near_edge
export concave_hull
export welch_test, welch_test_table
export stored_energy, side_counts, contact_changes, t1_events, topology_distribution,
    central_moment,
    topology_moments, power_spectrum, spectral_exponent, mean_t1, yield_strain
export unwrap_track, mean_squared_displacement, furth_mean_squared_displacement, furth_fit,
    natural_units
export furth_exponent, optimal_interval, max_slope_interval, mean_velocity,
    polarization_statistics
export velocity_components, heading_histogram, directed_furth_mean_squared_displacement,
    directed_furth_fit, chemotactic_efficiency, velocity_autocorrelation,
    displacement_autocorrelation, displacement_histogram
export skeletonize, skeleton_graph, skeleton_counts
export spanning_cluster, percolates, pair_graph
export sprout_length, width_profile, sprout_thickness
export lineage, clone_sizes
export rod_segments, rod_centroids, rod_shape, rod_directions, aligned_clusters,
    largest_cluster_fraction, cluster_size_distribution, orientational_order, rod_motion,
    track_speed, motion_efficiency, relaxation_fit, split_segments, steepest_rise

include("peaks.jl")
include("profiles.jl")
include("graphs.jl")
include("chains.jl")
include("compare.jl")
include("concave_hull.jl")
include("edges.jl")
include("foam.jl")
include("motility.jl")
include("polarization.jl")
include("chemotaxis.jl")
include("skeleton.jl")
include("clusters.jl")
include("sprouts.jl")
include("lineage.jl")
include("starruss.jl")

end
