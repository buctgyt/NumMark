"""Metadata-only RP2 task contract namespace."""

from .downstream_linear import DownstreamLinearSpec
from .objective import TaskObjectiveSpec, TeacherSpec
from .teacher_jacobian import TeacherJacobianSpec

__all__ = [
    "DownstreamLinearSpec",
    "TaskObjectiveSpec",
    "TeacherJacobianSpec",
    "TeacherSpec",
]
