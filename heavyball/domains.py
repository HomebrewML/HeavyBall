"""Bind mathematical domains independently of storage and execution placement."""

from dataclasses import dataclass, replace
from fnmatch import fnmatchcase

import torch

from .state import Scalar, initializer_identity, prepare_history, prepare_operation
from .transforms import Chain, _recipe, _Result, apply_recipe, transition_recipe


@dataclass(frozen=True)
class Group:
    inner: object
    name: str

    @property
    def needs_observations(self):
        return self.inner.needs_observations

    def bind(self, parameters):
        if not isinstance(parameters, dict):
            raise ValueError("a group domain must be bound over named members at the routing boundary")
        return self.inner.bind(parameters)

    def describe(self):
        return {"group": self.name, "inner": self.inner.describe()}


def group(inner, *, name):
    """Run once over the named tensor dictionary, with one shared history.

    Missing members remain in that dictionary with zero directions and false
    activity masks. The domain's observation/update clocks advance once when
    any member is active/updated. Group fields declare their shapes explicitly.
    """
    from .transforms import _recipe

    if not isinstance(name, str) or not name:
        raise ValueError("a group domain requires a nonempty name")
    return Group(_recipe(inner), name)


@dataclass(frozen=True)
class Route:
    rules: dict
    default: object

    @property
    def needs_observations(self):
        return any(recipe.needs_observations for recipe in (*self.rules.values(), self.default))

    def select(self, name):
        matches = [recipe for pattern, recipe in self.rules.items() if fnmatchcase(name, pattern)]
        if len(matches) > 1:
            raise ValueError(f"ambiguous overlapping routes for {name}")
        return matches[0] if matches else self.default

    def bind(self, parameter):
        raise ValueError("routes require logical names from optimizer binding")

    def describe(self):
        return {"routes": {pattern: recipe.describe() for pattern, recipe in self.rules.items()},
                "default": self.default.describe()}


def route(rules, *, default):
    """Select recipes at binding with nonoverlapping logical-name glob patterns."""
    from .transforms import _recipe

    if any(not isinstance(pattern, str) for pattern in rules):
        raise TypeError("route selectors must be logical-name glob patterns")
    return Route({pattern: _recipe(recipe) for pattern, recipe in rules.items()}, _recipe(default))


@dataclass(frozen=True)
class MapParameters:
    inner: object
    collection = True

    @property
    def has_transition(self):
        return getattr(self.inner, "has_transition", False)

    @property
    def needs_observations(self):
        return self.inner.needs_observations

    def bind(self, parameters):
        if not isinstance(parameters, dict):
            raise ValueError("map_parameters requires a named group domain")
        children = tuple(self.inner.bind(p) for p in parameters.values())
        schemas = tuple({key: replace(spec, shape="parameter" if spec.shape == "parameter" else spec.shape_for(p),
                                     dtype=spec.dtype_for(p))
                         for key, spec in child.schema().items()} for p, child in zip(parameters.values(), children))
        return BoundMap(children, tuple(parameters), schemas, {name: i for i, name in enumerate(parameters)})

    def describe(self):
        return {"map_parameters": self.inner.describe()}


@dataclass(frozen=True)
class BoundMap(Chain):
    names: tuple
    schemas: tuple
    indices: dict
    shared_context = ()

    def bind(self, parameters):
        return self

    def schema(self, path="recipe"):
        result = {}
        for i, (name, schema) in enumerate(zip(self.names, self.schemas)):
            prefix = f"{path}/{i}"
            physical = self.children[i].schema()
            for key, spec in schema.items():
                if key not in physical:
                    continue
                result[f"{prefix}{key[len('recipe'):]}"] = replace(spec, initial=0, owner=name,
                                                                 initialized_by=f"{prefix}/@initialized")
            result[f"{prefix}/@initialized"] = replace(Scalar(dtype=torch.bool), owner=name)
            result[f"{prefix}/@updates"] = replace(Scalar(dtype=torch.int64), owner=name)
        return result

    def parameter_configurations(self, path="recipe"):
        return tuple(self.configurations(path))

    def configurations_for(self, name, path="recipe"):
        index = self.indices[name]
        return self.children[index].configurations(f"{path}/{index}")

    def describe(self):
        initializers = [{key: initializer_identity(spec.initial)
                         for key, spec in child.schema().items()} for child in self.children]
        return {"map_parameters": dict(zip(self.names, (child.describe() for child in self.children))),
                "initializers": initializers}

    def apply(self, direction, state, configs, context, path="recipe"):
        return self._apply(direction, state, configs, context, path, None)

    def transition(self, parameter, state, configs, context, training, path="recipe"):
        return self._apply(parameter, state, configs, context, path, training)

    def _apply(self, direction, state, configs, context, path, training):
        lifecycle = {f"{path}/{i}/{name}" for i in range(len(self.children)) for name in ("@initialized", "@updates")}
        state = prepare_operation({key: spec for key, spec in self.schema(path).items() if key in lifecycle},
                                  direction, state, context)
        updated, retained, values, masks = dict(state), dict(state), {}, {}
        prototype = next(iter(direction.values()))
        is_iterate = prototype.new_tensor(training is not None, dtype=torch.bool)
        seen = torch.zeros_like(is_iterate)
        valid = torch.ones_like(is_iterate)
        for i, (name, child) in enumerate(zip(self.names, self.children)):
            prefix = f"{path}/{i}"
            initialized, clock = f"{prefix}/@initialized", f"{prefix}/@updates"
            schema = child.schema(prefix)
            active = context["active"][name]
            point = direction[name] if training is not None else context["parameter"][name]
            inputs = {**context, **{key: context[key][name] for key in ("parameter", "gradient", "active", "observation")},
                      "update_clock": state[clock], "lr": context["member_terminal"][name][0],
                      "weight_decay": context["member_terminal"][name][1], "logical_names": (name,),
                      "history_initialized": state[initialized], "initialization_parameter": point}
            local = prepare_operation(schema, direction[name], {key: state[key] for key in schema if key in state},
                                      {**inputs, "history_initialize": False})
            if training is None:
                immediate = {key: spec for key, spec in schema.items() if key not in context.get("deferred_history", ())}
                local.update(prepare_history(immediate, point, local, {key: local[key].dtype for key in immediate},
                                             state[initialized], active, encoded=False))
            def reduce_member(value, operation, name=name):
                return context["reduce"]({name: value}, operation)

            inputs["reduce"] = reduce_member
            configuration = context["member_configs"][name]
            if training is None:
                output_dtype = child.result_dtype(direction[name].dtype) if hasattr(child, "result_dtype") else direction[name].dtype

                def apply(value, *history):
                    proposal = apply_recipe(child, value, dict(zip(schema, history)), configuration, inputs, prefix)
                    if proposal.value.dtype != output_dtype or any(
                            proposal.state[key].dtype != source.dtype or proposal.retained[key].dtype != source.dtype
                            for key, source in zip(schema, history)):
                        raise ValueError("a conditional map requires declared result precision; use output_dtype and explicit state dtypes")
                    outputs = (proposal.value, *(proposal.state[key] for key in schema),
                               *(proposal.retained[key] for key in schema), proposal.ready,
                               torch.as_tensor(proposal.is_iterate, dtype=torch.bool, device=value.device),
                               torch.as_tensor(proposal.valid, dtype=torch.bool, device=value.device))
                    return tuple(part.clone(memory_format=torch.contiguous_format) for part in outputs)

                def skip(value, *history):
                    return (torch.zeros_like(value, dtype=output_dtype, memory_format=torch.contiguous_format),
                            *(part.clone(memory_format=torch.contiguous_format) for part in history),
                            *(part.clone(memory_format=torch.contiguous_format) for part in history),
                            torch.zeros_like(active), torch.zeros_like(active), torch.ones_like(active))

                output = torch.cond(active, apply, skip, (direction[name], *local.values()))
                result = _Result(output[0], dict(zip(schema, output[1:1 + len(schema)])), output[-3],
                                 dict(zip(schema, output[1 + len(schema):-3])), output[-2], valid=output[-1])
            elif getattr(child, "has_transition", False):
                active = active & state[initialized]

                def change(point, *history):
                    proposal = transition_recipe(child, point, dict(zip(schema, history)), configuration, inputs, training, prefix)
                    if proposal.value.dtype != point.dtype or any(proposal.state[key].dtype != source.dtype
                                                                  for key, source in zip(schema, history)):
                        raise ValueError("a conditional mode transition requires matching input/result dtypes")
                    if not proposal.is_iterate:
                        raise ValueError("persistent-mode transitions must propose explicit iterates")
                    outputs = (proposal.value, *(proposal.state[key] for key in schema),
                               *(proposal.retained[key] for key in schema), proposal.ready, proposal.valid)
                    return tuple(value.clone(memory_format=torch.contiguous_format) for value in outputs)

                def keep(point, *history):
                    return (point.clone(memory_format=torch.contiguous_format),
                            *(value.clone(memory_format=torch.contiguous_format) for value in history),
                            *(value.clone(memory_format=torch.contiguous_format) for value in history),
                            torch.zeros_like(active), torch.ones_like(active))

                output = torch.cond(active, change, keep, (point, *local.values()))
                result = _Result(output[0], dict(zip(schema, output[1:1 + len(schema)])), output[-2],
                                 dict(zip(schema, output[1 + len(schema):-2])), True, valid=output[-1])
            else:
                active = torch.zeros_like(active)
                result = _Result(point, local, active, local, True)
            if training is None:
                torch._assert_async((~active) | (~seen) | (result.is_iterate == is_iterate),
                                    "mapped members must agree on directions versus explicit iterates")
                is_iterate, seen = torch.where(active, result.is_iterate, is_iterate), seen | active
            for key in schema:
                updated[key] = torch.where(active, result.state[key], local[key])
                retained[key] = torch.where(active, result.retained[key], local[key])
            masks[name] = active & result.ready
            valid = valid & ((~active) | result.valid)
            values[name] = torch.where(masks[name], result.value, torch.zeros_like(result.value))
            if training is None:
                updated[clock] = state[clock] + masks[name].to(torch.int64)
                retained[clock] = state[clock]
                updated[initialized] = retained[initialized] = state[initialized] | active
        return _Result(values, updated, prototype.new_ones((), dtype=torch.bool), retained,
                       is_iterate if training is None else True, masks, valid)


def map_parameters(inner):
    """Map a recipe over group members with independent initialization and clocks."""
    return MapParameters(_recipe(inner))


@dataclass(frozen=True)
class Domain:
    identity: str
    indices: tuple
    names: tuple
    recipe: object
    grouped: bool

    def values(self, values):
        return dict(zip(self.names, (values[i] for i in self.indices))) if self.grouped else values[self.indices[0]]


def bind_domains(recipe, parameters, names):
    pending = {}
    for index, (parameter, name) in enumerate(zip(parameters, names)):
        selected = recipe.select(name) if isinstance(recipe, Route) else recipe
        key = (("group", selected.name) if isinstance(selected, Group) else
               ("collection", id(selected)) if getattr(selected, "collection", False) else ("parameter", name))
        if key in pending and pending[key][0] is not selected:
            raise ValueError(f"group domain {selected.name} has conflicting recipes")
        pending.setdefault(key, (selected, []))[1].append(index)
    domains = []
    for (kind, name), (selected, indices) in pending.items():
        indices = tuple(indices)
        keys = tuple(names[i] for i in indices)
        grouped = kind != "parameter"
        point = dict(zip(keys, (parameters[i] for i in indices))) if grouped else parameters[indices[0]]
        if kind == "collection":
            name = keys[0]

            def members(recipe):
                if not getattr(recipe, "collection", False):
                    return MapParameters(recipe)
                if isinstance(recipe, Chain):
                    return replace(recipe, children=tuple(members(child) for child in recipe.children))
                return recipe

            selected = members(selected)
        domains.append(Domain(f"{kind}/{name}", indices, keys, selected.bind(point), grouped))
    return tuple(domains)
