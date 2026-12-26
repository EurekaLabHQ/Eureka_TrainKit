"""Model adapters package — PLANNED, not yet implemented.

Responsibility: adapters for classical ML (scikit-learn), deep learning
(PyTorch), and LLMs (Hugging Face Transformers, PEFT). Implementations must
satisfy ``trainkit.core.interfaces.Trainer`` and register via
``trainkit.core.registry`` under the ``trainers`` category.

Hardware independence is achieved through the hardware package.
"""
