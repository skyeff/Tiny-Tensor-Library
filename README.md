# Tensoria

**A self-contained tensor algebra library for Python — disciplined, minimal,
uncompromising.**

Tensoria implements fundamental matrix and tensor operations through pure
Python, eschewing external dependencies. The architecture privileges functional
composition, recursive descent, and operator overloading to achieve algebraic
expressiveness within syntactic economy.

---

## Philosophy

Modern numerical libraries accumulate vast surface areas—hundreds of methods,
arcane configurations, dependency graphs sprawling across ecosystems. Tensoria
rejects this accretion. It provides precisely what elementary tensor algebra
demands: construction, transformation, reduction, composition. Nothing
extraneous survives.

The implementation employs self-applying lambda recursion and higher-order
patterns throughout, compressing algorithms into terse yet legible expressions.
Where clarity conflicts with brevity, clarity prevails—but never at the cost of
conceptual precision.

---

## Architecture

**Core Abstraction**: The `Tensor` class encapsulates nested homogeneous lists
of arbitrary depth, exposing immutable dimensional properties (`shape`, `ndim`,
`size`) alongside compositional methods for algebraic manipulation.

**Computational Strategy**: Recursion replaces iteration; lambda expressions
subsume auxiliary definitions; operator overloading (`+`, `*`, `@`) surfaces
mathematical notation directly in syntax.

**Dependency Profile**: Zero external libraries. Pure Python semantics govern
all operations.

---

## Installation

Copy `tensoria.py` into your project directory. No package manager, no virtual
environment, no registry—just raw source.

```python
from tensoria import Tensor
```

---

## Quickstart

### Construction

```python
# Explicit initialization
A = Tensor([[1, 2, 3], [4, 5, 6]])

# Factory methods
zeros = Tensor.zeros((3, 3))          # Null tensor
identity = Tensor.eye(4)              # Kronecker delta matrix
sequence = Tensor.arange(0, 10, 2)    # Arithmetic progression
partition = Tensor.linspace(0, 1, 5)  # Uniform subdivision
```

### Algebraic Operations

```python
B = Tensor([[7, 8, 9], [10, 11, 12]])

# Elementwise addition and Hadamard product
C = A + B
D = A * B

# Scalar homothety
E = A * 3

# Matrix multiplication (inner product)
M = Tensor([[1, 2], [3, 4]])
N = Tensor([[5, 6], [7, 8]])
product = M @ N  # [[19, 22], [43, 50]]

# Transposition
M_T = M.transpose()
```

### Transformation

```python
# Functorial mapping
squared = A.map(lambda x: x ** 2)

# Morphism of shape
reshaped = A.reshape((3, 2))

# Linearization
flattened = A.flatten()

# Conditional selection
result = Tensor.where(
    Tensor([[1, 0], [0, 1]]),
    Tensor([[10, 20], [30, 40]]),
    Tensor([[50, 60], [70, 80]])
)  # [[10, 60], [70, 40]]
```

### Reduction and Analysis

```python
# Total summation
total = A.sum()              # 21

# Axial collapse
row_sums = A.sum(axis=1)     # Tensor([6, 15])
col_sums = A.sum(axis=0)     # Tensor([5, 7, 9])

# Statistical measures
average = A.mean()           # 3.5

# Lp norms
euclidean = Tensor([3, 4]).norm()      # 5.0
manhattan = Tensor([1, 2, 3]).norm(p=1) # 6.0

# Truncation
clipped = A.clip(2, 5)       # Values constrained to [2, 5]
```

---

## API Reference

### Properties

| Property | Description | Complexity |
|----------|-------------|------------|
| `shape` | Dimensional tuple | O(d) |
| `ndim` | Depth of nesting | O(1) |
| `size` | Total element count | O(1) |

### Instance Methods

| Method | Signature | Returns |
|--------|-----------|---------|
| `flatten()` | `() → Tensor` | 1D tensor via lexicographic traversal |
| `reshape(shape)` | `(tuple) → Tensor` | Morphism preserving cardinality |
| `transpose()` | `() → Tensor` | Index permutation Aᵢⱼ ↦ Aⱼᵢ |
| `map(fn)` | `(Callable) → Tensor` | Uniform function application |
| `sum(axis)` | `(int\|None) → Tensor\|float` | Axial or total reduction |
| `mean()` | `() → float` | Arithmetic average |
| `norm(p)` | `(int) → float` | Lp norm ‖x‖ₚ |
| `clip(min, max)` | `(float, float) → Tensor` | Value truncation |

### Operators

| Operator | Operation | Example |
|----------|-----------|---------|
| `+` | Elementwise addition | `A + B` |
| `*` | Hadamard product / scalar scaling | `A * B`, `A * 3` |
| `@` | Matrix multiplication | `A @ B` |

### Static Constructors

| Method | Signature | Description |
|--------|-----------|-------------|
| `zeros(shape)` | `(tuple) → Tensor` | Null tensor |
| `ones(shape)` | `(tuple) → Tensor` | Unit tensor |
| `eye(n)` | `(int) → Tensor` | Identity matrix |
| `arange(start, stop, step)` | `(float, float, float) → Tensor` | Arithmetic progression |
| `linspace(start, stop, num)` | `(float, float, int) → Tensor` | Uniform partition |
| `where(cond, x, y)` | `(Tensor, Tensor, Tensor) → Tensor` | Conditional selection |

---

## Design Principles

**Recursive Descent**: Algorithms traverse structure via self-application
rather than explicit loops. This compresses logic while maintaining structural
transparency.

**Lambda Calculus Influence**: Self-applying anonymous functions (`lambda f:
f(f, ...)`) eliminate auxiliary definitions, expressing fixed-point recursion
compactly.

**Operator Semantics**: Mathematical notation surfaces directly—`@` for matrix
product, `*` for Hadamard multiplication—reducing cognitive distance between
concept and syntax.

**Immutability Bias**: Methods return new tensors rather than mutating state,
though underlying lists remain technically mutable for performance.

**Zero Configuration**: No initialization, no global state, no context
managers. Instantiate and compute.

---

## Limitations

- **No Broadcasting**: Operands must match dimensionally. Broadcasting logic
adds complexity disproportionate to core mission.

- **No GPU Acceleration**: Pure Python precludes hardware optimization. For
large-scale computation, graduate to NumPy or JAX.

- **Minimal Validation**: Dimension mismatches trigger raw exceptions. The
library assumes competent usage.

- **Floating-Point Naïveté**: No special handling for numerical stability,
epsilon comparisons, or overflow. Standard IEEE 754 behavior applies.

---

## Performance Characteristics

Tensoria prioritizes **algorithmic clarity** over raw throughput. Recursive
Python incurs overhead; for production-scale workloads exceeding 10³ elements,
compiled libraries dominate. This implementation serves pedagogical,
prototyping, and embedded contexts where dependency hygiene outweighs execution
speed.

**Complexity bounds** (d = depth, n = size):
- Construction: O(n)
- Elementwise ops: O(n)
- Matrix product: O(n³) for square matrices
- Transpose: O(n)
- Reduction: O(n)

---

## Use Cases

**Educational**: Transparent implementation reveals algorithmic structure
without library abstraction layers obscuring fundamentals.

**Embedded Systems**: Zero-dependency profile suits constrained environments
where package managers or network access prove infeasible.

**Prototyping**: Rapid iteration without build systems, virtual environments,
or dependency resolution.

**Reference Implementation**: Serve as canonical specification for tensor
semantics in projects requiring behavioral replication.

---

## Example: Solving Linear Systems via Gaussian Elimination

```python
# Augmented matrix [A|b]
A = Tensor([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
b = Tensor([[8], [-11], [-3]])

# Forward elimination (manual row operations)
# Implementation left as exercise—library provides primitives,
# not specialized algorithms

# Back substitution yields solution
```

Tensoria supplies the substrate; domain-specific algorithms remain yours to construct.

