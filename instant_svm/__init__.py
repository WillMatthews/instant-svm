"""instant-svm: Generate calibrated linear SVM weights from natural-language descriptions."""

from instant_svm.model import GeneratedSVM, InstantSVMHypernet, compute_hypernet_loss

__all__ = ["GeneratedSVM", "InstantSVMHypernet", "compute_hypernet_loss"]
