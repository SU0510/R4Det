"""CBM: CandidateBeliefMemory for the SGCB head (me_rssm/cbm).

Candidate-level probabilistic belief memory: one detached card per top-K
decoded candidate (position / velocity / uncertainty / pooled ctx feature),
Dreamer-style predict -> correct across the frames of one sample, consumed
by ``SGCBAnchor3DHead`` as zero-initialised detached trunk context.

Importing this package is optional for the registry (CBM is not a registry
module); it exists so a config can declare ``custom_imports`` and so the
head can import the memory type without ordering surprises. See
me_rssm/cbm/cbm_memory.py for the mechanism contract and
me_rssm/cbm/test_cbm.py for the CPU unit tests (T1-T9).
"""

from .cbm_memory import CandidateBeliefMemory

__all__ = ['CandidateBeliefMemory']
