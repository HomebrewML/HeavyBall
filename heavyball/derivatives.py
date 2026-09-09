"""Differentiate the captured loss before lowering the whole phase to Inductor."""

import copy
import operator

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_leaves

from . import compiler
from .programs import _snapshot, buffer_layouts


@torch.library.custom_op("heavyball::hvp_request", mutates_args=())
def request(loss: torch.Tensor, parameters: list[torch.Tensor], points: list[torch.Tensor],
            vectors: list[torch.Tensor], buffers: list[torch.Tensor], snapshots: list[torch.Tensor],
            active: torch.Tensor, scale: torch.Tensor, default_vector: bool,
            random_policy: str) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    raise RuntimeError("HVP requests must be lowered before numerical execution")


@request.register_fake
def _request_metadata(loss, parameters, points, vectors, buffers, snapshots, active, scale,
                      default_vector, random_policy):
    return ([torch.empty_like(p) for p in parameters], [torch.empty_like(p) for p in parameters],
            loss.new_empty((), dtype=torch.float32))


def compile_derivative(graph, examples, *, mode=None, options=None):
    nodes = list(graph.graph.nodes)
    queries = [node for node in nodes if node.target == torch.ops.heavyball.hvp_request.default]
    if len(queries) != 1:
        raise RuntimeError("a derivative phase must contain exactly one HVP request")
    if any(isinstance(node.target, torch._ops.HigherOrderOperator) for node in nodes):
        raise NotImplementedError("HVP custom backward rules and higher-order loss operators are not yet supported")
    query, = queries
    (loss, parameter_nodes, point_nodes, vector_nodes, buffer_nodes, snapshot_nodes,
     active_node, scale_node, default_vector, random_policy) = query.args
    placeholders = [node for node in nodes if node.op == "placeholder"]
    groups = (parameter_nodes, point_nodes, vector_nodes, buffer_nodes, snapshot_nodes,
              (active_node,), (scale_node,))
    if any(node not in placeholders for group in groups for node in group):
        raise RuntimeError("HVP inputs must retain their original tensor bindings")
    # Each name below is where that input sits in the traced phase's argument list.
    slots = [[placeholders.index(node) for node in group] for group in groups]
    parameters, points, vectors, buffers, snapshots = slots[:5]
    (active,), (scale,) = slots[5], slots[6]
    layouts = buffer_layouts(tuple(examples[i] for i in snapshots))
    trainable = tuple(i for i, index in enumerate(parameters) if examples[index].requires_grad)
    forward_inputs = {i for i, node in enumerate(placeholders) if any(user is not query for user in node.users)}

    def guard(values):
        parameter_storage = {values[i].untyped_storage()._cdata for i in (*parameters, *points)}
        buffer_storage = {values[i].untyped_storage()._cdata for i in buffers}
        if parameter_storage & buffer_storage:
            raise NotImplementedError("HVP buffers cannot alias optimized parameter storage")
        for i in (forward_inputs | set(buffers)) - set(parameters):
            value = values[i]
            if not isinstance(value, torch.Tensor):
                continue
            if value.requires_grad and not value.is_leaf:
                raise NotImplementedError("HVP captured nonleaf dependencies must be recomputed inside loss=")
            if i not in buffers and value.untyped_storage()._cdata in parameter_storage | buffer_storage:
                raise NotImplementedError("HVP external storage aliases must be constructed inside loss=")
        if buffer_layouts(tuple(values[i] for i in snapshots)) != layouts:
            raise RuntimeError("HVP buffer alias layout changed; rebind the derivative phase")

    guard(examples)
    outputs = next(node for node in nodes if node.op == "output").args[0]
    dependent = {}

    def depends(node):
        if not isinstance(node, torch.fx.Node):
            return False
        if node.name not in dependent:
            dependent[node.name] = node is query or any(depends(value) for value in node.all_input_nodes)
        return dependent[node.name]

    extras = list(dict.fromkeys(node for node in tree_leaves(outputs)
                               if isinstance(node, torch.fx.Node) and not depends(node)))
    scalar_graph = copy.deepcopy(graph)
    copied = {node.name: node for node in scalar_graph.graph.nodes}
    next(node for node in scalar_graph.graph.nodes if node.op == "output").args = (
        (copied[loss.name], *(copied[node.name] for node in extras)),)
    original = {node.name: node for node in nodes}
    # FX's generic DCE can discard call_method mutations that the loss reads.
    for node in reversed(list(scalar_graph.graph.nodes)):
        if node.op != "output" and depends(original[node.name]):
            scalar_graph.graph.erase_node(node)
    scalar_graph.recompile()

    def lowered(*args):
        point = tuple(args[points[i]] for i in trainable)
        valid = torch.isfinite(args[scale]) & (args[scale] > 0)
        divisor = torch.where(valid, args[scale], torch.ones_like(args[scale]))
        directions = tuple(args[vectors[i]].detach() for i in trainable)
        if default_vector:
            directions = tuple(torch.where(args[active][i],
                                           value.to(torch.promote_types(value.dtype, torch.float32)) / divisor, 0)
                               for i, value in zip(trainable, directions))

        def scalar(trainable_values):
            values = list(args)
            cloned = _snapshot(tuple(args[i] for i in snapshots), layouts)
            for i, value in zip(buffers, cloned):
                values[i] = value
            for i, j in zip(parameters, points):
                values[i] = args[j]
            for i, value in zip(trainable, trainable_values):
                values[parameters[i]] = value
            # Dynamo optimized grad-mode transitions for an outer no_grad entry.
            with torch.no_grad():
                result = scalar_graph(*values)
            return result[0], result[1:]

        def contraction(parameters):
            gradient, auxiliary = torch.func.grad(scalar, has_aux=True)(parameters)
            value = sum((g * v).sum() for g, v in zip(gradient, directions))
            return value, (gradient, auxiliary)

        if point:
            product, (gradient, auxiliary) = torch.func.grad(contraction, has_aux=True)(point)
        else:
            _, auxiliary = scalar(())
            gradient, product = (), ()
        for value in (*gradient, *product):
            valid = valid & torch.isfinite(value).all()
        gradient, product = dict(zip(trainable, gradient)), dict(zip(trainable, product))
        replacement = ([gradient[i].detach() if i in gradient else torch.zeros_like(args[j]) for i, j in enumerate(points)],
                       [product[i].detach() if i in product else torch.zeros_like(args[j]) for i, j in enumerate(points)],
                       (~valid).to(torch.float32))
        auxiliary = {node.name: value for node, value in zip(extras, auxiliary)}

        def materialize(node):
            if node is query:
                return replacement
            if node.name in auxiliary:
                return auxiliary[node.name]
            if node.target is operator.getitem:
                return materialize(node.args[0])[node.args[1]]
            raise RuntimeError("the internal HVP phase must return its request directly")

        return torch.fx.node.map_arg(outputs, materialize)

    derived = make_fx(lowered, tracing_mode="fake", _allow_non_fake_inputs=True)(*examples)
    inputs = [node for node in derived.graph.nodes if node.op == "placeholder"]
    protected = {inputs[i] for i in (*parameters, *points)}
    protected_storage = {node.meta["val"].untyped_storage()._cdata for node in protected}
    for node in derived.graph.nodes:
        schema = getattr(node.target, "_schema", None)
        if schema is None:
            continue
        for i, argument in enumerate(schema.arguments):
            if argument.alias_info is None or not argument.alias_info.is_write:
                continue
            value = node.args[i] if i < len(node.args) else node.kwargs.get(argument.name)
            for leaf in tree_leaves(value):
                if not isinstance(leaf, torch.fx.Node):
                    continue
                aliases = tree_leaves(leaf.meta.get("val"))
                if leaf in protected or any(isinstance(alias, torch.Tensor) and
                                           alias.untyped_storage()._cdata in protected_storage for alias in aliases):
                    raise NotImplementedError("HVP loss cannot mutate parameter or base-point storage")
    if random_policy == "" and any(torch.Tag.nondeterministic_seeded in getattr(node.target, "tags", ())
                                   for node in derived.graph.nodes):
        raise NotImplementedError("stochastic HVP requires an explicit homogeneous random_policy")
    derived.graph.eliminate_dead_code()
    derived.recompile()
    settings = dict(options or {})
    if random_policy:
        settings["fallback_random"] = random_policy == "native"
    compiled = compiler.heavyball_backend(derived, examples, mode=mode, options=settings)

    def run(*values):
        guard(values)
        return compiled(*values)

    return run


class LossDerivative:
    def __init__(self):
        self.loss = None
        self.buffer_layout = None

        def phase(parameters, points, vectors, buffers, snapshots, active, scale, default_vector, random_policy):
            with torch.enable_grad():
                value = self.loss()
            return request(value, list(parameters), list(points), list(vectors), list(buffers),
                           list(snapshots), active, scale, default_vector, random_policy)

        self.phase = compiler.compile_phase(phase)
