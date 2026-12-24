"""Phonon-guided nudged elastic bands for crystal transitions."""
from importlib import import_module

from .version import __version__
from .band import PhoNEB
from .path import interpolate
from .modes import Mode
from .phonons import GammaModes
from .workflow import relax, release

__all__ = ["PhoNEB", "Mode", "GammaModes", "interpolate", "relax", "release", "__version__"]

# Explicit imports from earlier scripts still resolve, without loading the
# full surface, curvature and response stack for every band calculation.
_LEGACY = {
    "core": (
        "VCNEB", "VCNEBState", "apply_chain_state", "infer_atom_mapping", "interpolate_vcneb",
        "path_geometry_diagnostics", "read_chain_trajectory", "run_vcneb",
        "validate_atom_mapping", "validate_candidate_cell_step", "validate_path_geometry",
    ),
    "calculator": (
        "CalculatorCapabilities", "CalculatorCapabilityError", "classify_calculator_failure",
        "inspect_calculator", "validate_calculator", "validate_image_calculators",
    ),
    "periodic_path": (
        "minimum_image_path_lift", "validate_periodic_path_lift",
    ),
    "path_work": (
        "phonon_path_work",
    ),
    "continuous_projection": (
        "continuous_reference_coordinates", "project_reference_basis",
    ),
    "joint_stencil": (
        "JointCurvatureProbe", "DirectionalJointCurvature", "joint_curvature_probes",
        "assemble_joint_directional_curvature",
    ),
    "channel_competition": (
        "ChannelPath", "summarize_competing_paths", "compare_channel_selectivity",
    ),
    "modes": (
        "build_direction_basis", "build_mode_basis", "direction_basis_conflicts",
        "mode_guided_path", "project_path_onto_modes",
    ),
    "executor": (
        "ImageEvaluation", "ThreadedCalculatorExecutor",
    ),
    "qe": (
        "attach_qe_calculators", "load_approved_qe_pseudopotential_manifest",
        "make_ase_espresso_factory", "static_qe_input_data", "validate_qe_pseudopotentials",
    ),
    "backends": (
        "BackendSpec", "attach_image_calculators", "backend_capability_matrix", "backend_specs",
        "get_backend_spec", "make_ase_calculator_factory", "make_ase_abinit_factory",
        "make_ase_cp2k_factory", "make_ase_lammps_factory",
    ),
    "phonons": (
        "PhonopyGammaEigenpairs", "anchored_gamma_axis_weights", "diagonalize_gamma_modes",
        "force_constants_to_eV_per_A2", "gamma_modes_from_phonopy_eigenpairs",
        "identify_acoustic_modes", "load_gamma_force_constants",
        "load_phonopy_gamma_eigenpairs", "phonopy_gamma_eigenpairs",
        "project_displacements_onto_gamma_modes", "save_phonopy_gamma_eigenpairs",
        "tangent_mode_overlaps",
    ),
    "analysis": (
        "dominant_mode_indices", "mode_contribution_fractions", "path_reaction_coordinate",
    ),
    "mode_surface": (
        "ModePlane", "ModeEnergyGrid", "FrozenModeSurface", "ConditionalBranchOutcome",
        "ConditionalModePoint", "ConditionalModeSurface", "ConditionalSurfaceContinuityAudit",
        "audit_conditional_surface_continuity", "OrthogonalCurvatureAudit",
        "audit_orthogonal_curvature", "PairedEnergyCurvatureAudit",
        "audit_paired_energy_curvature", "DirectionalCurvatureConsistencyAudit",
        "audit_directional_curvature_consistency", "CurvatureEnergyResolutionScreen",
        "screen_curvature_energy_resolution", "orthogonal_branch_seeds",
        "sample_frozen_mode_surface", "sample_conditional_mode_surface",
        "relax_orthogonal_at_q",
    ),
    "conditional_evidence": (
        "ConditionalPointEvidence", "ConditionalHoldout", "ConditionalInterpolationScreen",
        "screen_conditional_interpolation",
    ),
    "conditional_coverage": (
        "ConditionalProbeSpec", "ConditionalProbePlan", "ConditionalProbeRecord",
        "ConditionalProbeResult", "ConditionalProbeCoverage", "register_conditional_probe_plan",
        "audit_conditional_probe_coverage",
    ),
    "slab_boundary": (
        "symmetric_inplane_vcneb_boundary",
    ),
    "epitaxial_boundary": (
        "ClampedPlaneBoundary", "ClampedPlaneFilter", "clamped_plane_vcneb_boundary",
        "cell_work_derivative",
    ),
    "active_curvature": (
        "ActiveJointCurvatureCoordinates",
    ),
    "biaxial_curvature": (
        "BiaxialClampedCurvatureCoordinates",
    ),
    "stationary_branch": (
        "StationaryQuadraticPoint", "StationaryQuadraticBranch", "stationary_quadratic_branch",
    ),
    "stationary_gap": (
        "StationaryResponseContract", "ControlledStationaryModel", "StationaryGapResponse",
        "restricted_stationary_gap_response",
    ),
    "shared_initial_response": (
        "SharedInitialEnergyResponse", "SharedInitialGapResponse",
        "stationary_gap_with_shared_initial_energy",
    ),
    "reference_cell": (
        "ReferenceCellCoordinates",
    ),
    "nested_response": (
        "MeasuredStationaryCentre", "NestedControlResult", "NestedGapResult",
        "nested_stationary_controls", "nested_stationary_gap_responses",
        "NestedSharedInitialGapResult", "nested_stationary_gaps_with_shared_initial_energy",
    ),
    "response_cost": (
        "ResponseEvaluationCost", "recorded_response_dataset_cost",
    ),
    "mode_evaluator": (
        "CalculatorModeEvaluator",
    ),
    "clamped_mode_coordinates": (
        "ClampedModeCoordinates",
    ),
    "biaxial_mode_coordinates": (
        "BiaxialClampedModeCoordinates",
    ),
    "reference_transport": (
        "TransportedAtomicReference", "transport_atomic_reference_span",
    ),
    "mode_subspace": (
        "phonon_subspace", "run_phonon_release", "StrictModeSubspace",
        "strict_mode_subspace_for_vcneb", "EndpointCompletedModeSubspace",
        "endpoint_completed_mode_subspace_for_vcneb", "make_vcneb_subspace_artifact",
        "load_vcneb_subspace_artifact",
    ),
    "provenance": (
        "compare_endpoint_records", "endpoint_structure_record",
        "validate_static_endpoint_identity",
    ),
    "config": (
        "RunConfig", "prepare_run",
    ),
    "optimizer_registry": (
        "OptimizerSpec", "get_optimizer_spec", "optimizer_capability_matrix", "optimizer_specs",
    ),
}
_MODULES = {name: module for module, names in _LEGACY.items() for name in names}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module 'phoneb' has no attribute {name!r}")
    value = getattr(import_module("." + _MODULES[name], __name__), name)
    globals()[name] = value
    return value
