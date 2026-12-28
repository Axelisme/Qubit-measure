"""Standalone numeric-array/JSON containers and independent Labber codecs.

Exports load their owner on first use, so path helpers do not require HDF5.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .comment import encode_labber_comment
    from .container import inspect, load, read_doc, read_docs, read_variable, save
    from .container_models import (
        Axis,
        Container,
        ContainerAttrs,
        ContainerInfo,
        FormatError,
        GroupSource,
        JsonObject,
        JsonScalar,
        Variable,
        VariableSchema,
    )
    from .container_nodes import json_text, validate_variable
    from .container_v4 import ContainerV4, load_native, load_v4, save_v4
    from .data_array import ArrayValues, AttrValue, DataArray
    from .data_array_nodes import validate_data_arrays, variable_from_array
    from .grouped import load_grouped_labber_data
    from .json_values import json_values_equal
    from .labber_container import read_labber
    from .labber_reader import load_labber_data, load_labber_logs
    from .labber_schema import cast_labber_values, validate_labber_payload
    from .labber_writer import write_labber
    from .models import (
        DataVariable,
        GroupedLabberData,
        LabberData,
        LabberMetadata,
        LabberPayload,
    )
    from .paths import (
        format_ext,
        reserve_labber_filepath,
    )
    from .spectrum_source import read_spectrum_source

__all__ = [
    "save",
    "load",
    "read_doc",
    "read_docs",
    "read_variable",
    "inspect",
    "Axis",
    "Variable",
    "VariableSchema",
    "validate_variable",
    "DataArray",
    "validate_data_arrays",
    "variable_from_array",
    "ContainerV4",
    "load_native",
    "load_v4",
    "save_v4",
    "ArrayValues",
    "AttrValue",
    "Container",
    "ContainerAttrs",
    "ContainerInfo",
    "FormatError",
    "GroupSource",
    "JsonObject",
    "JsonScalar",
    "encode_labber_comment",
    "LabberPayload",
    "LabberMetadata",
    "LabberData",
    "DataVariable",
    "GroupedLabberData",
    "write_labber",
    "read_labber",
    "read_spectrum_source",
    "validate_labber_payload",
    "cast_labber_values",
    "load_labber_data",
    "load_labber_logs",
    "load_grouped_labber_data",
    "json_values_equal",
    "json_text",
    "format_ext",
    "reserve_labber_filepath",
]

_EXPORT_MODULES = {
    "save": ".container",
    "load": ".container",
    "read_doc": ".container",
    "read_docs": ".container",
    "read_variable": ".container",
    "inspect": ".container",
    "Axis": ".container_models",
    "Variable": ".container_models",
    "VariableSchema": ".container_models",
    "validate_variable": ".container_nodes",
    "DataArray": ".data_array",
    "validate_data_arrays": ".data_array_nodes",
    "variable_from_array": ".data_array_nodes",
    "ContainerV4": ".container_v4",
    "load_native": ".container_v4",
    "load_v4": ".container_v4",
    "save_v4": ".container_v4",
    "ArrayValues": ".data_array",
    "AttrValue": ".data_array",
    "Container": ".container_models",
    "ContainerAttrs": ".container_models",
    "ContainerInfo": ".container_models",
    "FormatError": ".container_models",
    "GroupSource": ".container_models",
    "JsonObject": ".container_models",
    "JsonScalar": ".container_models",
    "encode_labber_comment": ".comment",
    "LabberPayload": ".models",
    "LabberMetadata": ".models",
    "LabberData": ".models",
    "DataVariable": ".models",
    "GroupedLabberData": ".models",
    "write_labber": ".labber_writer",
    "read_labber": ".labber_container",
    "read_spectrum_source": ".spectrum_source",
    "validate_labber_payload": ".labber_schema",
    "cast_labber_values": ".labber_schema",
    "load_labber_data": ".labber_reader",
    "load_labber_logs": ".labber_reader",
    "load_grouped_labber_data": ".grouped",
    "json_values_equal": ".json_values",
    "json_text": ".container_nodes",
    "format_ext": ".paths",
    "reserve_labber_filepath": ".paths",
}


def __getattr__(name: str) -> object:
    """Load an exported codec or value type only when the caller selects it."""
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List public exports without loading their owners."""
    return sorted(set(globals()) | set(__all__))
