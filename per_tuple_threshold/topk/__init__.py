"""Top-k vote: reuse the similarity-weighted majority of the k nearest cached answers.

Built on top of ``per_tuple_threshold.joint`` (its runs, concat vectors and SemCache evaluation).
Run with ``python -m per_tuple_threshold.topk.vote``."""
