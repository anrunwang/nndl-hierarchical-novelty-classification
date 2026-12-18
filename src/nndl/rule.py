"""Hierarchical label selection and the two-level novelty decision."""
import numpy as np

from nndl.classes import NOVEL_SUB, NOVEL_SUPER, ClassSpace


def head_group(probabilities: np.ndarray, space: ClassSpace) -> tuple[np.ndarray, np.ndarray]:
    """Return the winning superclass and its subclass mask, using the caller's probability precision."""
    superclass = space.super_probabilities(probabilities).argmax(axis=1)
    return superclass, space.subclass_mask(superclass)


def best_subclass(probabilities: np.ndarray, in_group: np.ndarray) -> np.ndarray:
    """Return contiguous subclass indices within the predicted group."""
    return np.where(in_group, probabilities, -np.inf).argmax(axis=1)


def reconstruction_scores(errors: np.ndarray, in_group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use all reconstructions for superclass novelty and the winning group for subclass novelty."""
    return errors.min(axis=1), np.where(in_group, errors, np.inf).min(axis=1)


def apply_thresholds(superclass, original_subclass, super_score, sub_score, tau0, tau_sub):
    """A score equal to its threshold is known. Superclass novelty overrides both labels."""
    sub_limits = np.array([tau_sub[int(group)] for group in superclass])
    is_novel_super = np.asarray(super_score) > tau0
    is_novel_sub = np.asarray(sub_score) > sub_limits
    return (np.where(is_novel_super, NOVEL_SUPER, superclass),
            np.where(is_novel_super | is_novel_sub, NOVEL_SUB, original_subclass))


def decide(p: np.ndarray, err: np.ndarray, space: ClassSpace, tau0: float,
           tau_sub: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return superclass and subclass predictions in the original label space."""
    probabilities = np.asarray(p, float)
    superclass, in_group = head_group(probabilities, space)
    subclass = space.to_orig(best_subclass(probabilities, in_group))
    super_score, sub_score = reconstruction_scores(np.asarray(err, float), in_group)
    return apply_thresholds(superclass, subclass, super_score, sub_score, tau0, tau_sub)
