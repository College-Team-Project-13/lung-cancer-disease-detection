"""TEST-ONLY stand-in for the `tabpfn` package.

Real TabPFN downloads pre-trained weights from Hugging Face on first use. For offline smoke tests
(CI, or machines without internet) put `tests/stubs` first on PYTHONPATH and this module replaces it
with a logistic regression behind the same API. NEVER use it for real predictions.
"""
__version__ = "stub"

from .classifier import TabPFNClassifier  # noqa: F401
