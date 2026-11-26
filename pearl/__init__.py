"""Pearl: verify hierarchical biological hypotheses on spatial and single-cell omics data.

Pearl takes a hypothesis stated at the level of a gene and an endpoint (a niche, a phenotype, time or species), searches the
data for the hidden levels in between (gene -> cell type -> niche -> endpoint), tests every link with published statistics and
returns a chain evidence score (CES) with the full evidence chain.
"""
from .agent import PearlAgent, PearlConfig, PearlHypothesis, chain_table
from .core import Pearl, list_results, load_result
from .data import PearlDataset
from .demo import demo_hypotheses, library_dir, list_demos, load_demo
from .evidence import PearlEvidenceStore
from .investigator import PearlInvestigator
from .llm import PearlLLM, PearlLLMError
from .skill import PearlSkillMemory, delete_skill, list_skills

__version__ = "1.0.0"
__all__ = ["Pearl", "PearlAgent", "PearlConfig", "PearlHypothesis", "PearlDataset", "PearlLLM", "PearlLLMError", "PearlSkillMemory",
           "PearlEvidenceStore", "PearlInvestigator", "load_demo", "list_demos", "library_dir", "demo_hypotheses", "list_skills",
           "delete_skill", "load_result", "list_results", "chain_table"]
