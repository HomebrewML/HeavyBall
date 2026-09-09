"""Logical state declarations; physical buffers never define state identity."""

from dataclasses import dataclass, field, replace
from functools import partial, reduce

import torch
from torch.utils._pytree import tree_leaves

from .compiler import functional_call
from .numerics import compute_dtype


def initializer_identity(value):
    if isinstance(value, partial):
        return {"function": initializer_identity(value.func), "args": value.args, "keywords": value.keywords}
    if callable(value):
        target = value if hasattr(value, "__qualname__") else type(value)
        return f"{target.__module__}.{target.__qualname__}"
    return value


@dataclass(frozen=True)
class StateSpec:
    kind: str
    shape: object = "parameter"
    initial: object = 0
    dtype: object = None
    encoding: object = None
    version: int = 1
    owner: object = None
    initialized_by: object = None

    def parameter_for(self, parameter):
        return (parameter[self.owner] if self.shape == "parameter" and isinstance(parameter, dict)
                and self.owner is not None else parameter)

    def shape_for(self, parameter):
        parameter = self.parameter_for(parameter)
        if self.shape == "parameter":
            if isinstance(parameter, dict):
                raise ValueError("group history requires an explicit logical shape")
            return tuple(parameter.shape)
        return tuple(self.shape(parameter) if callable(self.shape) else self.shape)

    def dtype_for(self, parameter):
        parameter = self.parameter_for(parameter)
        if isinstance(parameter, dict):
            return self.dtype or reduce(torch.promote_types, (compute_dtype(p.dtype) for p in parameter.values()))
        return self.dtype or compute_dtype(parameter.dtype)

    def compute_dtype_for(self, parameter, arithmetic):
        dtype = self.dtype_for(parameter)
        return torch.promote_types(dtype, arithmetic) if dtype.is_floating_point else dtype

    def initialize(self, parameter, buffer):
        parameter = self.parameter_for(parameter)
        if callable(self.initial):
            def initialize(value):
                return self.initial(value).to(dtype=buffer.dtype, memory_format=torch.contiguous_format, copy=True)

            return functional_call(initialize, parameter)
        return torch.full_like(buffer, self.initial)

    def storage_specs(self, parameter, path):
        if self.encoding is None:
            return {path: self}
        codec = self.encoding
        if not isinstance(codec, Codec):
            raise TypeError("state encoding must be a Codec")
        result = {path: replace(self, dtype=codec.dtype or self.dtype_for(parameter), encoding=None)}
        for name, auxiliary in codec.auxiliary.items():
            result[f"{path}/@{name}"] = replace(auxiliary,
                shape=self.shape if auxiliary.shape == "parameter" else auxiliary.shape,
                dtype=auxiliary.dtype or compute_dtype(self.dtype_for(parameter)),
                owner=self.owner, initialized_by=self.initialized_by)
        return result

    def decode(self, state, path, dtype, initialized=None):
        if self.encoding is None:
            return state[path].to(dtype)
        def reconstruct(primary, *auxiliary):
            return self.encoding.decode(primary, dict(zip(self.encoding.auxiliary, auxiliary)), dtype)

        values = (state[path], *(state[f"{path}/@{key}"] for key in self.encoding.auxiliary))
        if initialized is None:
            return reconstruct(*values)
        return torch.cond(initialized, reconstruct,
                          lambda primary, *auxiliary: torch.zeros_like(primary, dtype=dtype,
                                                                       memory_format=torch.contiguous_format), values)

    def encode(self, value, state, path, active=None):
        if self.encoding is None:
            return {path: value.to(state[path].dtype)}
        def persist(value, primary, *auxiliary):
            encoded, updated = self.encoding.encode(value, primary, dict(zip(self.encoding.auxiliary, auxiliary)))
            return (encoded, *(updated[key] for key in self.encoding.auxiliary))

        values = (value, state[path], *(state[f"{path}/@{key}"] for key in self.encoding.auxiliary))
        output = (persist(*values) if active is None else torch.cond(active, persist,
                  lambda value, *storage: tuple(part.clone(memory_format=torch.contiguous_format) for part in storage), values))
        return dict(zip((path, *(f"{path}/@{key}" for key in self.encoding.auxiliary)), output))


def prepare_history(schema, parameter, state, dtypes, initialized, active, *, encoded=True, initialize=True, prepare=None):
    """Prepare logical history at its operation, without changing persistent storage."""
    decoded = {path: spec.decode(state, path, dtypes[path],
                                state[spec.initialized_by] if spec.initialized_by is not None else initialized)
               if encoded else state[path].to(dtypes[path]) for path, spec in schema.items()}
    if not initialize:
        return decoded
    paths = tuple(path for path, spec in schema.items() if callable(spec.initial))
    seeded = {}
    if paths:
        def seed(parameter, *history):
            if prepare is not None:
                parameter = prepare(parameter)
            return tuple(schema[path].initialize(parameter, value) for path, value in zip(paths, history))

        values = torch.cond(active & ~initialized, seed,
                            lambda parameter, *history: tuple(value.clone(memory_format=torch.contiguous_format)
                                                               for value in history),
                            (parameter, *(decoded[path] for path in paths)))
        seeded = dict(zip(paths, values))
    return {path: seeded[path] if path in seeded else
            torch.where(initialized, value, schema[path].initialize(parameter, value))
            for path, value in decoded.items()}


def prepare_operation(schema, direction, state, context):
    """Materialize history once, at the real operation or conditional boundary."""
    common = reduce(torch.promote_types, (value.dtype for value in tree_leaves(direction)))
    arithmetic = {key: (direction[spec.owner].dtype if isinstance(direction, dict) and
                        spec.initialized_by is not None and spec.owner is not None else common)
                  for key, spec in schema.items()}
    if "history_storage" not in context:
        return {**state, **{key: (state[key].to(torch.promote_types(state[key].dtype, arithmetic[key]))
                                 if state[key].is_floating_point() else state[key]) for key in schema}}
    parameter = context["initialization_parameter"]
    dtypes = {key: spec.compute_dtype_for(parameter, arithmetic[key]) for key, spec in schema.items()}
    present, missing = {}, {}
    for key, spec in schema.items():
        if key in state:
            dtype = torch.promote_types(state[key].dtype, dtypes[key]) if state[key].is_floating_point() else state[key].dtype
            if spec.encoding is not None and dtype != state[key].dtype:
                raise ValueError("encoded history precision must be declared before its containing conditional boundary")
            present[key] = state[key].to(dtype)
        else:
            physical = context["history_specs"][key]
            missing[key] = replace(spec, encoding=physical.encoding, initialized_by=physical.initialized_by,
                                   initial=0 if key in context.get("deferred_history", ()) else spec.initial)
    prepared = prepare_history(missing, parameter, context["history_storage"], dtypes,
                               context["history_initialized"], torch.stack(tree_leaves(context["active"])).any(),
                               initialize=context["history_initialize"], prepare=context.get("history_prepare"))
    return {**state, **present, **prepared}


@dataclass(frozen=True)
class Codec:
    """Pure encode/decode actions with declared auxiliary storage.

    encode(value, primary, auxiliary) returns (primary, auxiliary).
    decode(primary, auxiliary, *, dtype) reconstructs the logical tensor.
    Actions must be deterministic and functional. Change version when changing
    the representation; dtype selects history storage, never model parameter dtype.
    Auxiliary fields declare zero-initialized physical storage; the first encode
    must produce every field. shard_local promises both actions commute with slicing.
    """

    encode_action: object
    decode_action: object
    auxiliary: dict = field(default_factory=dict)
    dtype: object = None
    version: int = 1
    shard_local: bool = False

    def __post_init__(self):
        if not isinstance(self.shard_local, bool):
            raise TypeError("codec shard_local must be a static boolean")
        if any(not isinstance(name, str) or not name or "/" in name for name in self.auxiliary):
            raise ValueError("codec auxiliary fields require nonempty names without slashes")
        if any(not isinstance(spec, StateSpec) or spec.encoding is not None for spec in self.auxiliary.values()):
            raise ValueError("codec auxiliary storage requires unencoded StateSpec fields")
        if any(not isinstance(spec.initial, (bool, int, float)) or spec.initial != 0 for spec in self.auxiliary.values()):
            raise ValueError("codec auxiliary fields declare zero-initialized storage; encode must produce every field")

    def decode(self, primary, auxiliary, dtype):
        def reconstruct(primary, auxiliary):
            value = self.decode_action(primary, auxiliary, dtype=dtype)
            if value.shape != primary.shape:
                raise ValueError("a codec changed its logical tensor shape")
            return value.to(dtype=dtype, memory_format=torch.contiguous_format, copy=True)

        return functional_call(reconstruct, primary, auxiliary)

    def encode(self, value, primary, auxiliary):
        def persist(value, primary, auxiliary):
            encoded, updated = self.encode_action(value, primary, auxiliary)
            if encoded.shape != primary.shape or set(updated) != set(auxiliary):
                raise ValueError("a codec changed its declared storage fields or shape")
            if any(updated[key].shape != source.shape for key, source in auxiliary.items()):
                raise ValueError("a codec changed an auxiliary storage shape")
            return encoded.to(dtype=primary.dtype, memory_format=torch.contiguous_format, copy=True), {
                key: updated[key].to(dtype=source.dtype, memory_format=torch.contiguous_format, copy=True)
                for key, source in auxiliary.items()}

        return functional_call(persist, value, primary, auxiliary)

    def describe(self):
        return {"encode": f"{self.encode_action.__module__}.{self.encode_action.__qualname__}",
                "decode": f"{self.decode_action.__module__}.{self.decode_action.__qualname__}",
                "version": self.version, "dtype": str(self.dtype), "shard_local": self.shard_local}


def _encode_corrected(value, primary, auxiliary):
    encoded = value.to(primary.dtype)
    return encoded, {"correction": value - encoded.to(value.dtype)}


def _decode_corrected(primary, auxiliary, *, dtype):
    return primary.to(dtype) + auxiliary["correction"].to(dtype)


def corrected(*, dtype=None):
    """Nearest primary plus a compute-precision residual, persisted atomically."""
    return Codec(_encode_corrected, _decode_corrected, {"correction": StateSpec("correction")}, dtype,
                 shard_local=True)


def Vector(initial=0, *, dtype=None, encoding=None):
    return StateSpec("vector", initial=initial, dtype=dtype, encoding=encoding)


def RMS(initial=0, *, dtype=None, encoding=None):
    return StateSpec("diagonal_rms", initial=initial, dtype=dtype, encoding=encoding)


def Scalar(initial=0, *, dtype=torch.float64, encoding=None):
    return StateSpec("invariant", shape=(), initial=initial, dtype=dtype, encoding=encoding)
