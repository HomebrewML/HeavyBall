"""Model-local observation lifetimes; hooks bind inputs, never update history.

The structured path assumes the declared objective is a sum of independent
example losses. It cannot infer the partition of an arbitrary scalar loss.
"""

import weakref
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
from torch.utils._pytree import tree_leaves, tree_map

from .compat import backward_identity, checkpoint_contexts
from .observations import Contributions, Examples, LinearContributions, Producer, _EmbeddingFactors

_NATIVE_FORWARDS = {torch.nn.Linear: torch.nn.Linear.forward, torch.nn.Embedding: torch.nn.Embedding.forward}


def _native_forward(module):
    return (type(module) in _NATIVE_FORWARDS and
            getattr(module.forward, "__func__", None) is _NATIVE_FORWARDS[type(module)])


@dataclass
class Use:
    """One observed layer call, and the adjoints backward later hands back for it.

    `forward` identifies the model forward the call belonged to, `atoms` the
    example identity of each row, and `tasks` the autograd task each adjoint
    arrived on, which is how one backward's uses are told from another's.
    """

    module: object
    forward: int
    rule: object
    parameters: dict
    saved: object
    versions: tuple
    atoms: tuple
    explicit: bool
    adjoints: list = field(default_factory=list)
    tasks: list = field(default_factory=list)


class AdjointContributions(Contributions):
    def __init__(self, adjoint):
        self.adjoint = adjoint
        self.capacity, self.shape = adjoint.shape[0], (adjoint.shape[-1],)
        self.prototype = adjoint
        self.valid = torch.ones(self.capacity, dtype=torch.bool, device=adjoint.device)


def _capture_linear(module, args, kwargs, output):
    x = args[0] if args else kwargs["input"]
    if x.ndim < 2:
        raise ValueError("linear observations require a leading example axis")
    return output, (x, output.dtype, module.bias is not None)


def _bind_linear(saved, adjoint):
    x, activation_dtype, bias = saved
    result = {"weight": LinearContributions([(x, adjoint)], activation_dtype=activation_dtype)}
    if bias:
        result["bias"] = AdjointContributions(adjoint)
    return result


def _capture_embedding(module, args, kwargs, output):
    x = args[0] if args else kwargs["input"]
    if x.ndim < 1:
        raise ValueError("embedding observations require a leading example axis")
    return output, (x, module.num_embeddings, module.padding_idx)


def _bind_embedding(saved, adjoint):
    x, vocabulary, padding = saved
    return {"weight": _EmbeddingFactors([(x, adjoint)], vocabulary, padding)}


_NATIVE_RULES = {torch.nn.Linear: Producer(_capture_linear, _bind_linear),
                 torch.nn.Embedding: Producer(_capture_embedding, _bind_embedding)}


class MaskedContributions(Contributions):
    def __init__(self, source, active):
        self.source, self.active = source, active
        self.shape, self.capacity, self.prototype = source.shape, source.capacity, source.prototype

    @property
    def valid(self):
        return self.source.valid & self.active


class IdentifiedContributions(Contributions):
    def __init__(self, atoms, *, source=None):
        atoms = tuple(tuple(pieces) for pieces in atoms)
        self.single_rows = all(len(pieces) == 1 for pieces in atoms)
        first = atoms[0][0][0] if atoms else source
        if first is None:
            raise ValueError("empty identified contributions require a declared source domain")
        self.capacity, self.shape, self.prototype = len(atoms), first.shape, first.prototype
        if any((source.shape, source.prototype.dtype, source.prototype.device) !=
               (self.shape, self.prototype.dtype, self.prototype.device)
               for atom in atoms for source, _ in atom):
            raise ValueError("shared contributions must agree on parameter domain and precision")
        groups = {}
        for atom, pieces in enumerate(atoms):
            for source, row in pieces:
                _, members = groups.setdefault(id(source), (source, defaultdict(list)))
                members[atom].append(row)
        self.groups = []
        for source, members in groups.values():
            rows, atoms = [], []
            for atom, pieces in members.items():
                rows.extend(pieces)
                atoms.extend([atom] * len(pieces))
            arrays = tuple(torch.tensor(value, dtype=torch.int64, device=self.prototype.device)
                           for value in (rows, atoms))
            self.groups.append((source, *arrays))
        self.groups = tuple(self.groups)

    @property
    def valid(self):
        counts = torch.zeros(self.capacity, dtype=torch.int64, device=self.prototype.device)
        for source, rows, atoms in self.groups:
            counts = counts.index_add(0, atoms, source.valid.index_select(0, rows).to(torch.int64))
        return counts > 0


class ModelObservations:
    def __init__(self, model, parameters, partition):
        if not isinstance(partition, Examples):
            raise TypeError("the structured model producer requires an Examples partition")
        self.model, self.parameters = model, {id(p): p for p in parameters}
        self._uses, self._stack, self._batches, self._handles = [], [], {}, []
        self._next_id = 0
        self._explicit_ids = None
        self._replay = ContextVar("heavyball_observation_replay", default=None)
        self._checkpoint_key = object()
        self._window = 0
        self.enabled = True
        modules, self._rules, self._native_modules = [], {}, set()
        names = dict(model.named_modules())
        if any(module not in names.values() for module in partition.producers):
            raise ValueError("producer overrides must belong to the registered model")
        self._producer_names = {}
        covered = set()
        for name, module in model.named_modules():
            local = [p for p in module.parameters(recurse=False) if id(p) in self.parameters]
            if (isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.training
                    and module not in partition.producers):
                raise ValueError("training BatchNorm couples examples; supply an exact contribution producer")
            if not local:
                continue
            rule = partition.producers.get(module)
            if rule is None and not _native_forward(module):
                raise ValueError(f"no structured contribution rule for {name or '<root>'} ({type(module).__name__}); "
                                 "supply an exact contribution producer")
            if rule is None and isinstance(module, torch.nn.Embedding) and (module.sparse or module.scale_grad_by_freq):
                raise ValueError("structured embedding observations require dense gradients without frequency scaling")
            if rule is None:
                rule = _NATIVE_RULES[type(module)]
                self._native_modules.add(module)
            self._rules[module] = rule
            self._producer_names[name] = rule.describe()
            covered.update(id(p) for p in local)
            modules.append(module)
        if covered != set(self.parameters):
            raise ValueError("every observed parameter needs a contribution producer")
        self._handles.append(model.register_forward_pre_hook(self._enter, with_kwargs=True))
        for module in modules:
            self._handles.append(module.register_forward_hook(self._capture, with_kwargs=True))
        self._handles.append(model.register_forward_hook(self._leave, always_call=True))

    def describe(self):
        return {"partition": "weighted_examples", "producers": self._producer_names}

    @property
    def pending(self):
        return bool(self._uses)

    def _enter(self, module, args, kwargs):
        if not self.enabled:
            return
        identity = self._next_id
        self._next_id += 1
        tensors = [x for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor) and x.ndim]
        self._batches[identity] = tensors[0].shape[0] if tensors else None
        self._stack.append(identity)

    @contextmanager
    def examples(self, identities):
        identities = tuple(identities)
        for identity in identities:
            hash(identity)
        previous, self._explicit_ids = self._explicit_ids, identities
        try:
            yield
        finally:
            self._explicit_ids = previous

    def _leave(self, module, args, output):
        if not self.enabled:
            return
        self._stack.pop()

    def _capture(self, module, args, kwargs, output):
        if not self.enabled:
            return
        if module in self._native_modules and not _native_forward(module):
            raise ValueError("the structured contribution rule requires the registered native forward")
        rule = self._rules[module]
        output, saved = rule.capture(module, args, kwargs, output)
        if not isinstance(output, torch.Tensor) or output.ndim < 1:
            raise ValueError("a producer must select a tensor with a leading example axis")
        replay = self._replay.get()
        checkpoints = checkpoint_contexts()
        if (not torch.is_grad_enabled() or not output.requires_grad) and not checkpoints and replay is None:
            return
        if replay is None:
            if not self._stack:
                raise RuntimeError("observed layers must run within the registered model forward")
            identity = self._stack[-1]
            if self._explicit_ids is not None and len(self._explicit_ids) != output.shape[0]:
                raise ValueError("one declared identity is required per example")
            atoms = (tuple(("explicit", key) for key in self._explicit_ids) if self._explicit_ids is not None
                     else tuple(("forward", identity, i) for i in range(output.shape[0])))
            provenance = (module, identity, self._batches[identity], atoms, self._explicit_ids is not None)
        else:
            events, position, _, _ = replay
            if position >= len(events) or events[position][0] is not module:
                raise RuntimeError("checkpoint recomputation changed the observed layer sequence")
            provenance = events[position]
            replay[1] += 1
        _, identity, batch, atoms, explicit = provenance
        # Nested initial checkpoint calls must record the enclosing replay's
        # identities, so their later backward replays the same sample population.
        for checkpoint, attribute in checkpoints:
            self._checkpoint_events(checkpoint, attribute).append(provenance)
        if output.shape[0] != batch:
            raise ValueError("the structured producer requires preserved leading example identity")
        if not torch.is_grad_enabled() or not output.requires_grad or (replay is not None and not replay[3]):
            return
        saved = tree_map(lambda value: value.detach() if isinstance(value, torch.Tensor) else value, saved)
        if any(not isinstance(value, (torch.Tensor, type(None), bool, int, float, str, torch.dtype, torch.device))
               for value in tree_leaves(saved)):
            raise TypeError("producer saved values must be tensors or immutable scalar metadata in a pytree")
        versions = tuple((value, value._version) for value in tree_leaves(saved) if isinstance(value, torch.Tensor))
        parameters = dict(module.named_parameters(recurse=False))
        use = Use(module, identity, rule, parameters, saved, versions, atoms, explicit)
        self._uses.append(use)
        semantic_task = None if replay is None else replay[2]
        window = self._window

        def bind_adjoint(adjoint):
            if self.enabled and self._window != window:
                raise RuntimeError("backward belongs to a cleared observation window")
            use.adjoints.append(adjoint.detach())
            use.tasks.append(backward_identity() if semantic_task is None else semantic_task)

        output.register_hook(bind_adjoint)

    def _checkpoint_events(self, checkpoint, attribute):
        if not hasattr(checkpoint, "_heavyball_observations"):
            checkpoint._heavyball_observations = {}
        records = checkpoint._heavyball_observations.get(self._checkpoint_key)
        if records is not None:
            return records
        records = checkpoint._heavyball_observations[self._checkpoint_key] = []
        original, observer = getattr(checkpoint, attribute), weakref.ref(self)
        parent = self._replay.get()
        inherited_task = None if parent is None else parent[2]
        window = self._window

        def replay(*args, **kwargs):
            owner = observer()
            if owner is None or not owner.enabled:
                return original(*args, **kwargs)
            if owner._window != window:
                raise RuntimeError("backward belongs to a cleared observation window")
            cursor = [records, 0, backward_identity() if inherited_task is None else inherited_task,
                      attribute == "run_function"]
            token = owner._replay.set(cursor)
            try:
                output = original(*args, **kwargs)
                if cursor[1] != len(records):
                    raise RuntimeError("checkpoint recomputation changed the observed layer sequence")
                return output
            finally:
                owner._replay.reset(token)

        setattr(checkpoint, attribute, replay)
        return records

    def bind(self):
        grouped = defaultdict(list)
        tasks = defaultdict(dict)
        for use in self._uses:
            for task in use.tasks:
                tasks[task][use.forward] = use.explicit
        if any(len(forwards) > 1 and not all(forwards.values()) for forwards in tasks.values()):
            raise ValueError("multiple model forwards in one backward have ambiguous example identity; "
                             "declare identities with optimizer.examples(ids)")
        for use in self._uses:
            if any(value._version != version for value, version in use.versions):
                raise RuntimeError("an observation input was modified before its optimizer step")
            for d in use.adjoints:
                sources = use.rule.bind(use.saved, d)
                if not isinstance(sources, dict) or any(name not in use.parameters for name in sources):
                    raise ValueError("a producer must return contributions keyed by direct parameter names")
                for name, parameter in use.parameters.items():
                    if id(parameter) not in self.parameters:
                        continue
                    source = sources.get(name)
                    if (not isinstance(source, Contributions) or tuple(source.shape) != tuple(parameter.shape)
                            or source.capacity != len(use.atoms) or source.prototype.device != parameter.device):
                        raise ValueError("producer contributions must match the captured parameter and example domains")
                    grouped[parameter].append((source, use.atoms))
        result = {}
        for parameter, sources in grouped.items():
            if len(sources) == 1 and len(set(sources[0][1])) == len(sources[0][1]):
                result[parameter] = sources[0][0]
            else:
                atoms = defaultdict(list)
                for source, identities in sources:
                    for row, atom in enumerate(identities):
                        atoms[atom].append((source, row))
                result[parameter] = IdentifiedContributions(atoms.values(), source=sources[0][0])
        return result

    def clear(self):
        self._window += 1
        self._uses.clear()
        self._batches.clear()

    def close(self):
        self.enabled = False
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear()
