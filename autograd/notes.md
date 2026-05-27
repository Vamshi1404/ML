# Backpropagation and Autograd Notes

## Table of Contents

1. [Fundamentals of Differentiation](#fundamentals-of-differentiation)
2. [The Value Class and Computational Graphs](#the-value-class-and-computational-graphs)
3. [Backpropagation Explained](#backpropagation-explained)
4. [Mathematical Operations and Their Gradients](#mathematical-operations-and-their-gradients)
5. [Neural Networks and Training](#neural-networks-and-training)

---

## Fundamentals of Differentiation

### What is a Derivative?

A derivative measures how much a function's output changes when its input changes slightly.

**Mathematical Definition:**

```
f'(x) = lim(h→0) [f(x+h) - f(x)] / h
```

**Intuition:** For a small increase in x by h, how many times does y deviate? In which direction?

**Example from your code:**

```python
def fun(x):
    return 3*x**2 + 2*x + 4

# For x=3:
# f'(x) = 6x + 2 = 6(3) + 2 = 20
# Numerical approximation:
h = 0.0001
y = (fun(3+h) - fun(3)) / h  # ≈ 20
```

**What this means:** At x=3, changing x by 1 unit causes y to change by approximately 20 units.

---

## The Value Class and Computational Graphs

### Purpose

Your `Value` class wraps scalar values and tracks:

- **data**: The actual numerical value
- **grad**: The gradient (derivative) with respect to the output
- **\_prev**: Child nodes (inputs to this operation)
- **\_op**: The operation that created this value
- **\_backward**: Function to compute gradient contribution

### Computational Graph

A computational graph is a directed acyclic graph (DAG) where:

- **Nodes** = Values and operations
- **Edges** = Dependencies between values

Example:

```python
x1 = Value(2.0)      # Input
w1 = Value(-3.0)     # Weight
x1w1 = x1 * w1       # Node: x1w1 = 2.0 * (-3.0) = -6.0
```

Graph structure:

```
x1 (2.0) --\
            }-- x1w1 (-6.0)
w1 (-3.0)--/
```

---

## Backpropagation Explained

### The Core Idea

Backpropagation computes gradients by applying the **chain rule** recursively from the output backward through the computational graph.

### Chain Rule

If `z = f(g(x))`, then:

```
dz/dx = (dz/dg) * (dg/dx)
```

In words: To find how much z changes with x, multiply the rate z changes with g by the rate g changes with x.

### How Your Code Works

#### Step 1: Build Topological Order (Forward Pass)

```python
def backward(self):
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)  # Visit children first
            topo.append(v)  # Add to list
    build_topo(self)
```

This creates an ordered list where dependencies come before dependents. Example:

- Operation order: x1 → x1w1 → x1w1+x2w2 → final output

#### Step 2: Initialize Output Gradient

```python
self.grad = 1.0  # dy/dy = 1
```

The output's gradient with respect to itself is 1.

#### Step 3: Backpropagate Through Operations

```python
for node in reversed(topo):
    node._backward()
```

For each node, we apply its `_backward()` function, which implements the chain rule.

### Example: Addition

```python
def __add__(self, other):
    out = Value(self.data + other.data, (self, other), "+")

    def _backward():
        self.grad += 1.0 * out.grad      # d(a+b)/da = 1
        other.grad += 1.0 * out.grad     # d(a+b)/db = 1

    out._backward = _backward
    return out
```

**Mathematics:**
If `c = a + b`, then:

- `dc/da = 1`
- `dc/db = 1`

When backpropagating, if we know `dc/dc = out.grad`, then:

- `a.grad += 1 * out.grad`
- `b.grad += 1 * out.grad`

---

## Mathematical Operations and Their Gradients

### Multiplication

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), "*")

    def _backward():
        self.grad += other.data * out.grad     # d(a*b)/da = b
        other.grad += self.data * out.grad     # d(a*b)/db = a

    out._backward = _backward
    return out
```

**Mathematics:**
If `c = a * b`, then:

- `dc/da = b`
- `dc/db = a`

**Intuition:** The gradient of a is proportional to b's value, and vice versa.

### Power

```python
def __pow__(self, other):
    out = Value(self.data ** other, (self,), f'**{other}')

    def _backward():
        self.grad += other * (self.data ** (other-1)) * out.grad

    out._backward = _backward
    return out
```

**Mathematics:**
If `y = x^n`, then:

- `dy/dx = n * x^(n-1)`

Example: `x^2` → gradient is `2*x`

### Hyperbolic Tangent (tanh)

```python
def tanh(self):
    x = self.data
    t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
    out = Value(t, (self,), 'tanh')

    def _backward():
        self.grad += (1 - t**2) * out.grad  # d(tanh)/dx = 1 - tanh²(x)

    out._backward = _backward
    return out
```

**Mathematics:**
`d(tanh(x))/dx = 1 - tanh²(x)`

This is an activation function that squashes outputs to [-1, 1].

### Exponential

```python
def exp(self):
    x = self.data
    out = Value(math.exp(x), (self,), "exp")

    def _backward():
        self.grad += out.data * out.grad  # d(e^x)/dx = e^x

    out._backward = _backward
    return out
```

**Mathematics:**
`d(e^x)/dx = e^x`

---

## Neural Networks and Training

### Building Blocks

Your code implements three classes:

#### 1. Neuron

```python
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        out = act.tanh()
        return out
```

A single neuron computes:

```
output = tanh(w₁*x₁ + w₂*x₂ + ... + wₙ*xₙ + b)
```

Where:

- `w`: weights (learnable parameters)
- `b`: bias (learnable parameter)
- `tanh`: activation function (introduces non-linearity)

#### 2. Layer

```python
class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
```

A layer contains multiple neurons, all receiving the same input but with different weights.

#### 3. MLP (Multi-Layer Perceptron)

```python
class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

An MLP stacks layers together. Input passes through each layer sequentially.

Example: `MLP(3, [4, 4, 1])` means:

- Input layer: 3 neurons
- Hidden layer 1: 4 neurons
- Hidden layer 2: 4 neurons
- Output layer: 1 neuron

### Training Loop

```python
for k in range(40):
    # 1. Forward pass: predict outputs
    ypred = [n(x) for x in xs]

    # 2. Compute loss (Mean Squared Error)
    loss = sum([(yout - ygt)**2 for ygt, yout in zip(ys, ypred)], Value(0.0))

    # 3. Zero gradients (clear old gradients)
    for p in n.parameters():
        p.grad = 0.0

    # 4. Backward pass: compute gradients
    loss.backward()

    # 5. Update parameters (gradient descent)
    for p in n.parameters():
        p.data += -0.01 * p.grad  # learning_rate = 0.01

    print(k, loss.data)
```

#### What Happens Step-by-Step

1. **Forward Pass:** Each input flows through the network, creating a computational graph. Outputs are predictions.

2. **Loss Computation:** Loss measures how wrong our predictions are.

   ```
   Loss = Σ(predicted_y - actual_y)²
   ```

3. **Zero Gradients:** Clear previous gradients so we only accumulate current ones.

4. **Backward Pass:** Starting from loss, compute how much each parameter contributed to the error.
   - The `loss.backward()` call traces back through the entire graph
   - Each parameter's gradient tells us: "if I increase this parameter slightly, loss changes by this amount"

5. **Parameter Update:** Move parameters in the direction that reduces loss.
   ```
   new_parameter = old_parameter - learning_rate * gradient
   ```

   - If gradient is positive, decrease parameter (reduces loss)
   - If gradient is negative, increase parameter (reduces loss)

---

## Key Mathematical Insights

### Why Backpropagation Works

Backpropagation efficiently computes all gradients by:

1. Using the chain rule to decompose complex gradients
2. Reusing intermediate gradients (dynamic programming)
3. Computing in reverse order (from output to inputs)

Without this, computing n parameter gradients would require n separate forward passes. Backprop does it in one forward + one backward pass.

### Gradient Descent

```
param_new = param_old - learning_rate * (dparam_loss)
```

The gradient `(dparam_loss)` points in the direction of steepest increase of loss. Moving opposite to it decreases loss.

### Loss Decreasing Over Time

In your output:

```
0: loss = 0.00015...
10: loss = 0.00011...
20: loss = 0.00009...
39: loss = 0.00006...
```

Loss decreases because gradients guide parameters toward values that minimize error.

---

## Summary

1. **Derivative** = Rate of change of output w.r.t. input
2. **Computational Graph** = DAG tracking how values depend on each other
3. **Backpropagation** = Reverse-mode differentiation using the chain rule
4. **Automatic Differentiation (AD)** = Your `Value` class implements this
5. **Gradient Descent** = Use gradients to update parameters and minimize loss
6. **Neural Networks** = Compose simple operations (multiply, add, tanh) into complex learnable functions

Your code demonstrates that even sophisticated neural networks are just layers of simple mathematical operations, and backpropagation efficiently computes how to adjust each operation to reduce error.
