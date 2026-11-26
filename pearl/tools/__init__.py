"""Pearl test libraries. `toolkit(d)` returns the library for a dataset's resolution and task."""
from __future__ import annotations

from . import singlecell, spatial

NODE_GOAL = {
    "N1_gene_to_cell": "Is the gene genuinely a property of this cell type (specific, intrinsic, not neighbourhood bleed)? Direction is always 'up' here.",
    "N2_cell_to_niche": "Does this cell type behave differently in the niche — a change of STATE (gene level) or only of ABUNDANCE? Choose comparison regions deliberately (a biologically matched alternative region as region_out is a strong test).",
    "N3_niche_to_phenotype": "Does the niche signal track the phenotype/time ACROSS INDEPENDENT UNITS? Distinguish INDUCTION (gene per cell: 'state', 'contrast', 'prevalence') from EXPANSION ('abundance', 'niche_size'). Test induction directly.",
}
NODE_GOAL_S = {
    "N1_gene_to_cell": NODE_GOAL["N1_gene_to_cell"],
    "N2_cell_to_niche": "TRAJECTORY: does the gene in this cell type follow a developmental program over time (rise / fall / peak)? Choose the species (compartment) in which to establish it, or the species-adjusted pooled trend. Prefer gene-level features (state, prevalence) over abundance.",
    "N3_niche_to_phenotype": "SPECIES: is that trajectory CONSERVED across the species (replication, stage-aligned profile correlation) or DIVERGENT in the claimed species (time x species interaction, onset shift, species-level difference)? Test what your chain claims.",
}
DEFAULT_TESTS_SPATIAL = {
    "N1_gene_to_cell": [("specificity", {}), ("program_coexpr", {}), ("local_contrast", {})],
    "N2_cell_to_niche": [("state_in_region", {}), ("abundance_in_region", {}), ("distance_gradient", {})],
    "N3_niche_to_phenotype": [("unit_feature_vs_phenotype", {"feature": "state"}), ("unit_feature_vs_phenotype", {"feature": "abundance"}), ("unit_feature_vs_phenotype", {"feature": "contrast"})],
}
DEFAULT_TESTS_SC = {
    "N1_gene_to_cell": [("specificity", {}), ("program_coexpr", {}), ("marker_auroc", {})],
    "N2_cell_to_niche": [("state_in_compartment", {}), ("abundance_in_compartment", {}), ("subtype_organ_restriction", {})],
    "N3_niche_to_phenotype": [("unit_feature_vs_phenotype", {"feature": "state"}), ("pseudobulk_de", {}), ("unit_feature_vs_phenotype", {"feature": "abundance"})],
}
DEFAULT_TESTS_S = {
    "N1_gene_to_cell": [("specificity", {}), ("program_coexpr", {}), ("marker_auroc", {})],
    "N2_cell_to_niche": [("unit_feature_vs_time", {"feature": "state"}), ("pseudobulk_de_time", {}), ("unit_feature_vs_time", {"feature": "prevalence"})],
    "N3_niche_to_phenotype": [("trend_replication_across_species", {"feature": "state"}), ("stage_aligned_profile_correlation", {"feature": "state"}), ("species_time_interaction", {"feature": "state"})],
}


def toolkit(d):
    return singlecell if d.resolution == "sc" else spatial


def default_tests(d):
    return DEFAULT_TESTS_S if d.task == "S" else DEFAULT_TESTS_SC if d.resolution == "sc" else DEFAULT_TESTS_SPATIAL


def node_goal(d, node):
    return (NODE_GOAL_S if d.task == "S" else NODE_GOAL)[node]


def list_tools(d):
    """{node: {tool: description}} for this dataset."""
    return {node: {k: v[1] for k, v in toolkit(d).tools_for(d)[node].items()} for node in d.chain}
