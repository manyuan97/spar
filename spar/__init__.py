"""SPAR: Scaling Pre-training for native Agentic Robot-use.

Core self-contained reference modules accompanying the SPAR Technical Report:
  - ``spar.protocol``: CUA-style multi-turn JSON control schema & BPE-safe prefill helpers.
  - ``spar.data_engine``: 4-stage physical setpoint tokenization & compact kinematic CoT builder.
  - ``spar.training``: Step-stratified 16K BFD packing & aspect-preserved ViT bucketing.
  - ``spar.rl``: Frontier-Discounted Policy Optimization (FDPO) & adaptive horizons (SCAH).
  - ``spar.inference``: Zero-weight online episode suffix-tree speculative drafter.
"""

__version__ = "0.1.0"
