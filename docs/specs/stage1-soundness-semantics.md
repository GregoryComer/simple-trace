# Stage 1 Trace Soundness, Assumptions, and Supported Semantics

## Status

This document captures the current stage-1 design for the new tracer. It is intentionally scoped to stage 1 only and does not constrain later lowering or compilation stages.

## Purpose

Stage 1 is a Python structural tracer. It captures Python control flow, object and container semantics, mutation, and call structure into a serializable, CPython-version-neutral IR package.

Stage 1 is not a tensor compiler. It does not require:

- tensor shape or dtype reasoning
- export-style proof obligations
- functionalization
- input shape or dtype specialization
- whole-program static resolution of every dynamic behavior before capture

Stage 1 also does not assign any special semantic meaning to training mode or grad mode. If traced code reads or writes related flags, they are treated as ordinary Python state unless an extern call explicitly consumes them.

The goal is broad traceability with a precise enough semantic contract that the resulting package can be interpreted faithfully outside the original capture environment.

## Soundness Target

Given:

- a program that stays within the supported semantics below
- a traced root module and reachable helper code that satisfy the capture assumptions below
- runtime inputs and state that satisfy the captured input and state contract
- no invalidation event after capture

then interpreting the stage-1 package should reproduce the same supported observable behavior as the original eager Python execution.

For stage 1, "observable behavior" primarily means:

- the same control-flow choices
- the same return values
- the same reads and writes to tracked Python objects and containers
- the same reads and writes to tracked module state
- the same tensor-level side effects as represented by extern op calls and mutation effects
- the same hook execution order when hooks are in scope

Stage 1 does not attempt to guarantee soundness for behavior intentionally modeled as opaque host effects.

## Non-Goals

Stage 1 does not attempt to:

- prove tensor shape legality
- prove dtype legality
- canonicalize the final operator set
- fully optimize or flatten the program
- convert the entire program into a purely functional IR
- reproduce arbitrary ambient Python runtime behavior outside the captured closed world

## Execution Model

Stage 1 assumes single-threaded eager execution of Python model code. It captures a closed world consisting of:

- traced Python functions and methods
- a snapshot of reachable persistent heap objects
- stable references to external symbols such as builtins, Python modules, torch/library symbols, and builtin types

The stage-1 package must be interpretable without depending on the original live Python process or the exact CPython version used during capture.

## Capture Assumptions

### 1. Fixed `nn.Module` Topology

The reachable module graph from the trace root is fixed for the lifetime of the trace.

This includes:

- submodule membership
- parameter and buffer membership
- module container membership such as `ModuleList`, `Sequential`, and module dictionaries
- forward pre-hook and forward hook membership and order, if hooks are in scope

This does not forbid mutation of tensor contents or ordinary tracked attributes. It forbids changing the structural graph itself.

### 2. Stable Global, Function, and Type Bindings

Global name resolution is assumed stable by object identity.

Examples:

- if `LOAD_GLOBAL` resolves to `torch.max`, that binding is assumed to keep referring to the same object
- user helper functions are assumed not to be rebound after capture
- participating user classes are assumed not to have their method tables or `__mro__` changed after capture

The tracer records resolved identities, not just textual names.

### 3. Closed-World Call Resolution

Every executed call site during capture must resolve into one of these categories:

- captured Python code
- a stable extern symbol
- an allowed host effect

Stage 1 does not require source-level static call resolution, but it does require that executed calls resolve into the closed world at capture time.

### 4. Stable Type Layout

For participating user-defined types, the following are assumed stable:

- instance layout
- attribute and method lookup behavior for accessed names
- descriptor behavior for accessed names
- inheritance relationships relevant to `isinstance` and method dispatch

Instance-level attribute dictionaries may still evolve if those mutations are represented explicitly by stage-1 semantics.

### 5. Attribute Mutation Restrictions

`setattr` on persistent tracked objects is restricted to constant attribute names.

Additionally:

- writes may target existing logical fields or create new constant-key attributes on tracked dict-backed objects
- dynamic attribute creation must be represented explicitly in the heap and state model
- creating new attributes on objects without supported dynamic attribute storage remains out of scope

Dynamic `getattr` is allowed in stage 1, but it remains a dynamic operation in the IR unless later specialized.

### 6. No Dynamic Code or Runtime Rebinding Tricks

The following are out of scope for sound stage-1 capture:

- `exec` and `eval`
- runtime code generation
- mutating module `__dict__` as part of traced behavior
- `STORE_GLOBAL` and `DELETE_GLOBAL`
- monkey-patching globals, functions, types, or library modules on the traced path
- dynamic import tricks used as part of runtime semantics

### 7. No Async or Coroutines

Data-dependent Python control flow is in scope. Async functions and coroutine semantics are not.

List, dict, and set comprehensions are explicitly in scope.

Generator support is split:

- generator expressions are important enough to keep in active scope for stage 1
- full resumable `yield`-based generator semantics may be deferred if they materially delay initial bring-up
- if full generator support is deferred, non-escaping generator expressions consumed by common builtins should still be considered part of the target coverage envelope

### 8. Trusted Type Hints When Present

Type hints are preserved and may be trusted as part of the input or state contract.

The current design assumes:

- preserved annotations are useful semantic metadata
- executions that violate trusted annotation contracts may invalidate the trace or trigger deopt
- traceability must not depend on complete or perfect annotation coverage

## Supported Semantics

Stage 1 is intended to support the following classes of behavior.

### Python Control Flow

- data-dependent `if` control flow
- loops induced by Python bytecode
- short-circuit boolean logic
- interprocedural helper calls across traced Python code
- list, dict, and set comprehensions
- generator expressions, at minimum for common non-escaping helper patterns if full generator support is deferred

Stage 1 uses a CFG-oriented IR rather than a purely structural control-flow representation.

### Scalars, Builtins, and Containers

- scalar arithmetic commonly seen in model code
- standard Python builtins commonly seen in model code
- list, tuple, dict, and set construction and access
- list, dict, and set comprehensions
- membership tests, length queries, and iteration patterns needed for model helpers
- container mutation when applied to tracked objects
- explicit support for the common builtin scalar and container families described by the stage-1 IR value model

### Object Semantics

- `getattr`, `setattr`, `delattr`, `getitem`, and `setitem`
- object identity where it matters for semantics
- reads from global singleton variables
- method dispatch on user objects and supported extern objects
- constant-key creation of previously unknown instance attributes on tracked dict-backed objects

### Mutation

- in-place tensor operations represented through extern calls and effect metadata
- mutation of tracked module state
- mutation of tracked container objects
- mutation of input-derived or persistent state objects, subject to the assumptions above

Training mode and grad mode are not special categories for stage 1. They are ordinary Python state or extern-call inputs when present.

### Hooks

If forward hooks are considered in scope for a traced model, stage 1 should preserve:

- forward pre-hook execution
- `forward`
- forward hook execution

with fixed membership and ordering.

Backward hooks, autograd tensor hooks, and global hooks are not part of the current guaranteed set.

### Library and Helper Code

Stage 1 should trace through Python helper code transitively, including helper libraries outside the user's repository, until it reaches a chosen extern boundary.

The decision to stop tracing is semantic, not package-based.

In practice:

- Python helper code with code objects is usually traced
- builtins, C-extension internals, and chosen runtime services are represented as extern or host-effect calls
- torch/library execution is usually represented by stable extern op or symbol calls rather than traced through internal Python implementation details
- user custom ops are represented as stable extern operator calls with the best available symbolic identity and any schema or effect metadata that can be captured at trace time

### Exceptions

Stage 1 should retain Python exception semantics if doing so does not materially block initial bring-up.

This is useful because:

- helper-heavy library code often uses `try` and `except` for fallback behavior
- exception-bearing control flow fits naturally in a CFG-based stage-1 IR
- later stages may still reject or drop exception-heavy regions without making stage-1 capture itself fail

At minimum, stage 1 should be able to represent explicit `raise` and traced handler structure when exceptions are retained.

### Polymorphic Inputs

Stage 1 must support polymorphic object inputs such as HF cache types without forcing a single concrete input specialization.

This implies support for:

- coarse object kinds
- nominal type facts
- union-like value facts
- protocol or capability-based reasoning for selected object families
- dynamic method dispatch in the IR

## Torch and Python Module Handling

### Torch Boundaries

Torch/library operations are expected to become extern calls in stage 1.

The tracer should prefer the most stable available identity, ideally:

- dispatcher or operator symbols when available
- otherwise a stable torch/library symbol

Stage 1 should attach semantic metadata such as:

- whether an op mutates an argument
- whether an op returns an alias or view
- whether an op is pure or metadata-only
- operator schema information when available

User custom ops are part of the expected supported set. If a custom op reaches native dispatch, stage 1 should stop at that boundary and encode a call to the stable operator symbol rather than trying to trace into the native implementation.

Stage 1 does not need to canonicalize or normalize the operator set beyond establishing stable symbol identity and effect metadata.

### Python Module Objects

Model `nn.Module` instances are tracked heap objects and part of persistent state.

Python module namespaces such as:

- `torch`
- `torch.nn`
- `torch.nn.functional`
- `math`
- `logging`

should generally not be modeled as live mutable heap objects. They are better represented as immutable extern namespace references or resolved away entirely to symbol refs.

## Global Resolution Model

Global name reads are modeled as reads from frozen bindings.

A resolved binding may refer to:

- a by-value constant
- a captured function
- a captured or extern type
- a heap object reference
- an extern symbol or namespace

The binding is assumed stable even if the referenced object itself is mutable and tracked by the heap model.

## Extern vs Host Effect vs Forbidden

Every non-inlined operation or call target should be classified as one of:

- `trace`: trace into Python code and capture it structurally
- `extern`: represent as a stable opaque symbol with defined call semantics
- `host_effect`: allow the effect but do not claim semantic transparency, for example logging
- `forbid`: reject or invalidate because the behavior violates the stage-1 soundness model

This classification is the primary mechanism for keeping stage 1 broad without requiring full Python runtime emulation.

## Invalidation Conditions

A stage-1 trace should be considered invalid or require retracing if any of the following occur:

- module topology changes
- hook membership or order changes
- a frozen global binding is rebound
- a participating function's code changes
- a participating type's layout, method table, or MRO changes
- a call site resolves to a target outside the captured closed world
- trusted type-hint contracts are violated, if those contracts were used as part of the trace contract

## Initial Scope Summary

Stage 1 should aim to support:

- dense HF and edge-model helper-heavy Python code
- dynamic Python control flow
- broad mutation and container semantics
- polymorphic object inputs
- list, dict, and set comprehensions
- generator expressions where feasible, even if full general generators are deferred
- tracing through arbitrary Python helper libraries until chosen extern boundaries

while relying on a narrow set of strong invariants:

- fixed module topology
- stable bindings and type layout
- closed-world call resolution
- no dynamic code generation or monkey-patching on the traced path
