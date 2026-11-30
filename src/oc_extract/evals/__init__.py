"""Score extraction runs against gold answers and evidence.

* :mod:`oc_extract.evals.gold` is the gold-file format;
* :mod:`oc_extract.evals.scoring` compares a run's JSONL records to it;
* :mod:`oc_extract.evals.adapters` converts public benchmark files
  (LegalBench-RAG, DocMath-Eval) from a local path into a bundle plus gold.
"""

from oc_extract.evals.adapters import convert_docmath, convert_legalbench_rag
from oc_extract.evals.gold import GoldEvidence, GoldFile, GoldItem, GoldStep
from oc_extract.evals.scoring import EvalReport, load_records, score_run

__all__ = [
    "EvalReport",
    "GoldEvidence",
    "GoldFile",
    "GoldItem",
    "GoldStep",
    "convert_docmath",
    "convert_legalbench_rag",
    "load_records",
    "score_run",
]
