"""Annotation operations at the dynamic core-to-form translation boundary."""

from collections.abc import Mapping
from operator import methodcaller
from types import UnionType
from typing import Annotated, Literal, TypeAliasType, Union, get_args, get_origin

from pydantic import BaseModel


def members(annotation: object) -> tuple[object, ...]:
    if isinstance(annotation, TypeAliasType):
        return members(annotation.__value__)
    args = get_args(annotation)
    if get_origin(annotation) is Annotated:
        return members(args[0])
    if get_origin(annotation) in (UnionType, Union):
        return tuple(member for arg in args for member in members(arg))
    return (annotation,)


def model_members[M: BaseModel](
    annotation: object, base: type[M]
) -> tuple[type[M], ...]:
    """Return the union members that are base or a subclass, in declaration order."""
    return tuple(
        member
        for member in members(annotation)
        if isinstance(member, type) and issubclass(member, base)
    )


def branch_metadata(annotation: object, member: type) -> tuple[object, ...]:
    """Read metadata on one type branch, including annotations inside nullable unions."""
    if isinstance(annotation, TypeAliasType):
        return branch_metadata(annotation.__value__, member)
    args = get_args(annotation)
    if get_origin(annotation) is Annotated:
        if member not in members(args[0]):
            return ()
        return (*branch_metadata(args[0], member), *args[1:])
    if get_origin(annotation) in (UnionType, Union):
        return tuple(item for arg in args for item in branch_metadata(arg, member))
    return ()


def union_type(items: tuple[object, ...]) -> object:
    return items[0] if len(items) == 1 else methodcaller("__getitem__", items)(Union)


def annotated_type(annotation: object, metadata: object) -> object:
    return methodcaller("__getitem__", (annotation, metadata))(Annotated)


def replace_models(
    annotation: object, replacements: Mapping[type[BaseModel], type[BaseModel]]
) -> object:
    """Replace model members while preserving union/branch metadata placement."""
    if isinstance(annotation, TypeAliasType):
        return replace_models(annotation.__value__, replacements)
    args = get_args(annotation)
    if get_origin(annotation) is Annotated:
        result = replace_models(args[0], replacements)
        for metadata in args[1:]:
            result = annotated_type(result, metadata)
        return result
    if get_origin(annotation) in (UnionType, Union):
        return union_type(tuple(replace_models(arg, replacements) for arg in args))
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return replacements.get(annotation, annotation)
    return annotation


def branch_tag(models: tuple[type[BaseModel], ...]) -> str | None:
    """Find a shared Literal field whose values distinguish every model branch.

    Return None without a common nonoverlapping tag. Ordinary constrained
    Literal fields with overlapping values do not identify a union branch.
    """
    if not models:
        return None
    for name in models[0].model_fields:
        choices = [
            get_args(info.annotation)
            if (info := model.model_fields.get(name)) is not None
            and get_origin(info.annotation) is Literal
            else ()
            for model in models
        ]
        values = [value for tags in choices for value in tags]
        if all(choices) and len(values) == len(set(values)):
            return name
    return None


def type_tag(model: type[BaseModel]) -> str | None:
    info = model.model_fields.get("type")
    if info is not None and get_origin(info.annotation) is Literal:
        tags = get_args(info.annotation)
        if len(tags) == 1 and isinstance(tag := tags[0], str):
            return tag
    return None
