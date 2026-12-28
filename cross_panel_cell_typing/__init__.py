"""Cross-panel cell typing with a shared-gene teacher and a target student."""

from .model import Teacher, call_target, fit_teacher

__all__ = ["Teacher", "fit_teacher", "call_target"]
