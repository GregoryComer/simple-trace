# Stage 1 IR, Data Types, and Capture Algorithm

## Status

This document describes the current stage-1 design only. Stage 1 is responsible for Python structural capture and packaging. It is not responsible for later tensor IR lowering or compilation.

## Core Idea

Stage 1 produces a serializable package containing:

- traced Python code in a version-neutral IR
- a snapshot of reachable persistent heap objects
- stable references to external symbols
- enough type and semantic metadata to interpret the captured program outside the original Python environment

The stage-1 IR is intentionally:

- CFG-based
- stackless
- boxed-value oriented
- explicit about mutation and effects
- only lightly typed

It should preserve Python semantics needed by model code without baking in CPython bytecode details or tensor-compiler assumptions.

Training mode and grad mode are not special semantic features in stage 1. They are represented only as ordinary Python state or extern-call inputs when referenced by traced code.

## Design Goals

Stage 1 should:

- capture data-dependent Python control flow
- preserve object, container, and mutation semantics
- preserve call structure across dense helper-heavy model code
- remain interpretable without the original live Python process
- avoid depending on tensor shape and dtype reasoning
- avoid forcing a single specialized input class at trace time
- support list, dict, and set comprehensions
- retain enough dynamicity to support generator-expression-heavy helper code

Stage 1 should not:

- normalize the final tensor op set
- fully functionalize mutation
- prove static legality of tensor operations
- require structural control-flow regions as the canonical representation

## Package Structure

The serialized stage-1 package should contain at least the following components.

### 1. Function Table

Each captured Python function or method body is stored as a `FuncDef`.

Suggested fields:

- `func_id`
- qualified name
- owning type, if any
- argument and local metadata
- CFG blocks and ops
- source span metadata
- annotation metadata
- closure or free-variable references

### 2. Type Table

Each participating type is represented by a stable `TypeRef`.

Two broad categories are useful:

- `CapturedTypeDef` for types whose semantics are embedded in the package
- `ExternTypeRef` for builtin, torch, stdlib, or C-backed types treated symbolically

Suggested `CapturedTypeDef` fields:

- `type_id`
- qualified name
- base type ids
- flags such as `is_nn_module` or `is_callable`
- used attribute names and their resolution info
- used method names and their resolution info
- layout metadata needed by the interpreter

### 3. Extern Table

The extern table holds stable symbols and namespaces that are not serialized as heap objects.

Examples:

- builtin functions such as `len`
- builtin types such as `list`
- Python module namespaces such as `math` or `torch.nn.functional`
- torch/library symbols
- dispatcher/operator symbols when available
- chosen host-effect services such as logging

### 4. Constant Pool

By-value constants are stored separately from heap objects.

Typical entries:

- `None`
- booleans
- integers
- floats
- strings
- bytes
- small immutable tuples

### 5. Heap Snapshot

Persistent Python objects reachable from the trace root are serialized into a heap/object graph snapshot.

The heap snapshot must preserve:

- object identity
- aliasing
- sharing
- cycles

Typical heap objects:

- the root `nn.Module`
- child modules
- config objects
- helper objects
- lists, dicts, sets, and tuples that are part of persistent state
- closure cells or other runtime objects that materially affect semantics

### 6. State Schema

The package should identify which heap objects or fields are persistent execution state and how they are addressed.

This should be rich enough to model:

- module attributes
- parameters and buffers
- hook lists
- tracked container fields
- other mutable persistent objects

## Value Model

The IR should use a small set of coarse value kinds. It should not try to encode the full Python type lattice directly into the core IR.

Suggested coarse kinds:

- `None`
- `Bool`
- `Int`
- `Float`
- `Complex`
- `Str`
- `Bytes`
- `Tuple`
- `List`
- `Dict`
- `Set`
- `FrozenSet`
- `Slice`
- `Range`
- `Ellipsis`
- `TensorLike`
- `TypeRef`
- `FuncRef`
- `BoundMethodRef`
- `ExternRef`
- `ExternNamespaceRef`
- `HeapObjRef`
- `PyObj`
- `Callable`
- `Unknown`

The important property is that the IR can distinguish obvious scalar and container cases without making traceability depend on precise inference.

### Python Builtin Type Mapping

The stage-1 interpreter should explicitly define how common Python runtime types map into coarse IR kinds.

Recommended baseline mapping:

- `NoneType` -> `None`
- `bool` -> `Bool`
- `int` -> `Int`
- `float` -> `Float`
- `complex` -> `Complex`
- `str` -> `Str`
- `bytes` -> `Bytes`
- `tuple` -> `Tuple`
- `list` -> `List`
- `dict` -> `Dict`
- `set` -> `Set`
- `frozenset` -> `FrozenSet`
- `slice` -> `Slice`
- `range` -> `Range`
- `EllipsisType` -> `Ellipsis`
- `type` -> `TypeRef`
- Python functions and code-backed methods -> `FuncRef` or `BoundMethodRef`
- builtin functions, builtin methods, and library namespaces -> `ExternRef` or `ExternNamespaceRef`
- tensor values and tensor-like extern objects -> `TensorLike`

Values outside this baseline set may still be represented, but should fall back to `HeapObjRef`, `ExternRef`, or `PyObj` rather than forcing new core IR kinds prematurely.

## Types, Hints, and Runtime Facts

Stage 1 should keep type information in three layers.

### 1. Coarse IR Kind

Every SSA value has a coarse runtime category suitable for interpretation.

### 2. Declared Type Metadata

Preserved type hints should be stored both:

- in raw form, close to the original Python annotation
- in a normalized `TypeExpr` form suitable for interpretation and later analysis

Useful normalized forms:

- `Any`
- `Nominal(TypeRef)`
- `Union(...)`
- `Optional(T)`
- `Tuple(...)`
- `List(T)`
- `Dict(K, V)`
- `Set(T)`
- `Literal(...)`
- `Callable`
- protocol-like or capability-set forms for selected extern families

### 3. Observed Facts

The tracer should attach observed facts to values and operations without making them part of the core IR type system.

Examples:

- exact runtime class id
- exact callable target
- exact attr slot or descriptor target
- tuple length
- literal dict key set
- exact constant or object identity
- definitely-tensor or definitely-non-tensor

These facts should be flow-sensitive where practical and may be widened aggressively at merges.

## Object and Module Representation

### Model `nn.Module` Instances

The initialized module hierarchy should be serialized as persistent heap objects and state, not reconstructed by replaying root constructors.

This means:

- the root module is a heap object
- child modules are heap objects
- parameters and buffers are state reachable from those objects
- module containers are persistent state objects
- instance attribute dictionaries are part of persistent state when traced code can create or mutate attributes dynamically

Root constructors are not part of the normal trace contract.

### Constructors

Constructors may still be traced if they execute during traced code, for example when ephemeral helper objects are created inside `forward`. They are not the mechanism for rebuilding the root model state.

### Python Module Namespaces

Python module namespaces such as `torch`, `torch.nn`, and `math` should generally be represented as immutable extern namespace refs, not live heap objects.

## Operation Set

The exact opcode inventory can evolve, but the initial IR should cover these classes of operations.

### Control Flow

- `branch`
- `jump`
- `return`
- `raise`
- `except_dispatch`
- `resume_raise`

The canonical control-flow form is a CFG with block arguments rather than a structural region IR.

### Object and Container Ops

- `getattr`
- `getattr_dyn`
- `hasattr`
- `setattr`
- `delattr`
- `getitem`
- `setitem`
- `delitem`
- `make_list`
- `make_tuple`
- `make_dict`
- `make_set`

### Python Semantics Ops

- `len`
- `contains`
- `iter_init`
- `iter_next`
- `bool`
- `type_of`
- `isinstance`
- `identity_eq`

### Scalar and Generic Ops

- `unary_op`
- `binary_op`
- `compare_op`
- `inplace_op`

### Call Ops

- `call`
- `call_method`
- `call_extern`
- `call_host_effect`

### Optional Guard or Fact Ops

These are not required for core semantics, but may be useful as attached facts or explicit optional operations.

- `guard_type`
- `guard_identity`
- `guard_const`

## Effect Model

Stage 1 should make effects explicit rather than hiding them behind nested expression trees.

At minimum, it is useful to distinguish:

- Python object and container state effects
- tensor-related effects
- host effects

One simple model is to thread logical effect state through operations conceptually, even if the surface IR is not purely functional.

Tensor computation itself is not reasoned about in stage 1, but tensor mutation and alias-relevant behavior must still be represented.

Custom ops should use the same effect model. A user custom op is just an extern operator call with stable operator identity plus any captured schema, alias, and mutation metadata.

## Control Flow Representation

The stage-1 IR should use block-argument SSA CFG form.

Reasons:

- Python source semantics are imperative and effectful
- mutation, aliasing, dynamic dispatch, and bailout-friendly execution fit CFG naturally
- control-flow reconstruction into structural regions can happen later if ever needed
- stage 1 must preserve taken and untaken branch structure, not merely the observed path

Source-level structure should still be preserved as metadata where useful:

- source spans
- loop headers and latches
- `break` and `continue` targets
- short-circuit origin metadata
- comprehension origin metadata
- exception handler and cleanup metadata

List, dict, and set comprehensions do not require special top-level IR forms. They can be captured either as ordinary nested code objects or normalized loop-based CFG during lifting.

Generator expressions are worth supporting because they frequently appear in helper-heavy code as inputs to builtins such as `any`, `all`, `sum`, `max`, `min`, and `next`. Full general `yield`-based generator support may still be staged separately if needed.

## Capture Algorithm

### 1. Hook Into Python Frame Evaluation

Use an eval-frame style capture mechanism rather than `sys.settrace`.

The goal is to work from actual code objects and bytecode while keeping access to runtime values needed for resolution.

### 2. Lift Bytecode to a Version-Neutral CFG

For each reached Python code object:

- disassemble bytecode
- build a bytecode CFG
- normalize CPython-version-specific details into a stable internal control-flow form

### 3. Eliminate the Operand Stack

Convert stack-based bytecode semantics into a stackless SSA form with block arguments.

This is the key step that decouples the package from CPython bytecode format details.

### 4. Resolve Runtime Semantics During Execution

While the program executes, record and resolve:

- global bindings
- closure values
- descriptor resolution
- dynamic `getattr` and `getitem` targets
- concrete call targets
- heap reads and writes
- hook dispatch
- exception dispatch and handler entry when exceptions are retained

### 5. Classify Calls and Globals

Every resolved target should fall into one of these buckets:

- `trace`
- `extern`
- `host_effect`
- `forbid`

This classification applies to both calls and global bindings.

### 6. Trace Python Callees Transitively

If a call target has a Python code object and is not deliberately treated as extern, capture it transitively as another `FuncDef`.

This should work across repository boundaries and into helper libraries.

### 7. Stop at Chosen Extern Boundaries

Typical extern boundaries:

- builtins
- C-extension code
- torch/library calls
- chosen runtime services such as logging

For extern calls, emit `call_extern` or `call_host_effect` and attach available semantic metadata.

User custom ops should be emitted the same way, using the best available stable operator identity and captured schema metadata when available.

### 8. Snapshot Reachable Heap State

Serialize the reachable persistent heap graph needed to interpret the traced program.

Prefer interning library objects as extern symbols instead of serializing large ambient runtime objects when possible.

### 9. Attach Facts and Metadata

Record:

- observed runtime classes
- resolved call targets
- attribute layout facts
- alias-relevant facts
- preserved source locations
- preserved annotations

These facts help later analysis but should not be required for core stage-1 interpretability.

## Globals

Global reads should be lowered as reads from frozen bindings.

Each resolved binding can point to:

- a by-value constant
- a captured function
- a captured or extern type
- a heap object
- an extern symbol or namespace

The binding itself is assumed stable by identity even if the object it names is mutable.

Global mutation and module-dictionary mutation are outside the normal stage-1 soundness contract.

## Calls and Dynamic Dispatch

Stage 1 should support capture-time devirtualization without requiring source-level static call resolution.

Examples that should work:

- a helper function loaded from a local variable
- an activation function selected from a dictionary
- a bound method call
- a callable object whose `__call__` resolves into the closed world

If a call remains genuinely dynamic, stage 1 may still represent it as a dynamic call as long as the target stays inside the closed-world contract.

## Polymorphic Inputs

Inputs such as HF cache objects must not force stage 1 into a single concrete input specialization.

The intended model is:

- coarse IR value kind such as `PyObj`
- declared type such as `Optional[Cache]`
- runtime facts such as exact observed class `DynamicCache`
- flow-sensitive refinements after `is None` or `isinstance`

Dynamic method calls on such objects should remain representable in stage 1.

## Torch Handling

Torch/library behavior should usually appear in stage 1 as stable extern calls rather than traced internal Python implementation.

Preferred extern identities:

- dispatcher or operator symbols when directly available
- otherwise stable torch/library symbol refs

Useful attached metadata:

- mutates argument
- returns alias or view
- pure metadata query
- opaque custom op
- operator schema when available

User custom ops should be encoded the same way. If a custom op reaches native dispatch, stage 1 should stop there and record the stable operator name plus schema and effect metadata rather than trying to trace native implementation details.

Torch library `nn.Module` implementations can initially be represented as extern module calls keyed by module type and state rather than always tracing through their internal Python wrappers.

## Serialization Strategy

The stage-1 package should distinguish these categories cleanly.

### By-Value Constants

- `None`
- booleans
- numbers
- strings
- bytes
- selected immutable tuples

### Symbolic Externs

- builtin functions and types
- Python module namespaces
- torch/library symbols
- dispatcher op symbols

### Captured Code

- user functions
- traced helper-library functions
- user methods

### Heap Objects

- model objects
- config objects
- persistent containers
- other mutable or identity-bearing objects

This split keeps the package serializable without pretending that all Python values are equal kinds of constants.

## Type Constants

Type objects should be serializable, but not as raw live CPython type objects.

Instead, stage 1 should use `TypeRef` values that refer to:

- `CapturedTypeDef`
- `ExternTypeRef`

This is sufficient to support:

- `type(x)`
- `isinstance`
- method lookup
- type-hint normalization

without requiring the original live runtime type objects.

## Example Shape of the IR

```text
func forward(%self, %x, %cache):
bb0:
  %scale = getattr %self, "scale"
  %out = call_extern "aten.mul.Tensor", [%x, %scale], {}
  %cache_phi = %cache
  %cache_is_none = identity_eq %cache_phi, None
  branch %cache_is_none, bb1, bb2

bb1:
  return %out

bb2:
  %cache2 = call_method %cache_phi, "update", [%out], {}
  return %out
```

This is intentionally:

- more structured than bytecode
- less nested than TorchScript trace IR
- still dynamic enough to represent Python object behavior directly

## Open Implementation Notes

The following design choices look useful for an initial implementation:

- keep the core IR only lightly typed
- store richer facts in side tables
- preserve annotations without requiring them
- model the root module graph as initial state rather than constructor replay
- trace helper Python code aggressively, regardless of repository boundary
- stop tracing at semantic extern boundaries rather than package boundaries
- keep exception semantics in stage 1 unless they materially block bring-up, since they improve helper-library coverage and fit CFG naturally
