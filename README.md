<p align="center">
  <img src="res/showcases/cover(AI_gen).jpeg" alt="Console Output Showcase">
</p>

# neural-net.cpp

![C++](https://img.shields.io/badge/C++_20%2F23-003A88?style=&logo=cplusplus&logoColor=white) ![License](https://img.shields.io/badge/MIT_License-242488) ![Purpose](https://img.shields.io/badge/Educational-orange) ![Category](https://img.shields.io/badge/Neural_Net-00B4D8) ![Dependencies](https://img.shields.io/badge/Zero_Dependencies-teal) ![Dependencies](https://img.shields.io/badge/SIMD_Accelerated-142850) ![OS](https://img.shields.io/badge/Windows%20%26%20Linux-purple)

A minimalist, zero-dependency neural network written from scratch in modern C++.
No PyTorch, no Python runtime, no heavy ML frameworks - just the core network, built for low overhead, deterministic memory layouts, and fast execution.

> **Scope:** `neural-net.cpp` is intentionally *just* the network. You provide a `.ini` definition and CLI hyperparameters; it trains, reports progress, and outputs the final weights and biases.

---

## Features & Engineering Highlights

- **Flat, SIMD-Friendly Memory Layout:** Each `Layer` (`struct`) stores its state (`weights`, `bias`, `z`, `avg_loss`) in contiguous 1D `std::vector<T>` buffers. Both `pass_forward()` and `back_prop()` operate across entire layers at once to keep memory access predictable and auto-vectorization-friendly.
- **Lightweight Custom PRNG (`RandomDevice::LFSR`):** Replaced the heavy `std::random_device` + `std::mt19937` stack (~2.5–5 KB state depending on platform) with a 16-byte custom Linear-Feedback Shift Register (LFSR). It satisfies C++'s uniform random bit generator requirements so it plugs straight into `<random>` utilities like `std::shuffle()`.
- **Custom `fast_abs()`:** Lightweight floating-point absolute value helper to avoid unnecessary overhead in hot loops.
- **`.ini`-Driven Configuration:** Network topology, training samples, and targets are parsed once from a single `.ini` file and kept in memory across runs.
- **Automatic Stagnation & Divergence Restarts:** Detects flat plateaus and sharp loss spikes (epoch-to-epoch delta `>= 0.5f`). When triggered, the network restarts with fresh initial weights without re-reading the `.ini` file.
- **Low-Overhead Buffered Logging:** To avoid I/O bottlenecks inside the training loop, logs are buffered into a single `std::stringstream` and flushed once at the end. Only key epochs are recorded: **Epoch 1**, **powers of two starting at 2⁹ (512)**, and **the success epoch + 1**.

---

## Training & Convergence Behavior

A training run succeeds as soon as an epoch's maximum loss drops below the user-defined `THRESHOLD` (`max_loss < THRESHOLD`).

> **Note on output values:** Because detailed metrics are collected on the epoch immediately following the success condition (`success_epoch + 1`), the final logged `max_loss` may occasionally equal `THRESHOLD` even though the stopping criterion was already satisfied.

On success, the program performs a single final dump containing the training summary along with the learned **weights and biases**.

---

## Build

Requires a C++20/23 compiler and CMake. No external libraries needed.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

---

## Usage

Pass the configuration file and training parameters via CLI arguments:

##### Windows:
```bash
./build/neural-net.cpp.exe <filename.ini> <exponent of max_epochs> <threshold> <learning_rate>
```
##### Linux:
```bash
./build/neural-net.cpp <filename.ini> <exponent of max_epochs> <threshold> <learning_rate>
```

### Example Input (`XORGate.ini`)

Minimal topology and training data used to verify convergence on a non-linearly separable problem (XOR):

```ini
# =========================================================
# Neural-Net Training File: XOR Gate
# Inputs:  a b
# Outputs: y   (y = a XOR b)
# =========================================================

# activation function codes:
# --------------------------
# 0 = ReLU
# 1 = Sigmoid
# 2 = Linear

[net]
topology = 2 4 4 1
act_code = 0 0 1

# samples: input -> target
[samples]
0 0 -> 0
0 1 -> 1
1 0 -> 1
1 1 -> 0
```

### Example Output

Short run showing training progress, buffered epoch snapshots, and the final exported weights/biases:

```Plaintext
$ ./build/bin/neural-net.cpp.exe XORGate.ini 20 0.0001 0.05

running epoch: 00000001
=======================
smpl: [0, 1]   trgt: [1]   out: [0.96112]   loss: [+0.03888]
smpl: [0, 0]   trgt: [0]   out: [0.90679]   loss: [-0.90679]
smpl: [1, 1]   trgt: [0]   out: [0.95395]   loss: [-0.95395]
smpl: [1, 0]   trgt: [1]   out: [0.56253]   loss: [+0.43747]

running epoch: 00001024
=======================
smpl: [1, 1]   trgt: [0]   out: [0.00077]   loss: [-0.00077]
smpl: [1, 0]   trgt: [1]   out: [0.99882]   loss: [+0.00118]
smpl: [0, 0]   trgt: [0]   out: [0.00107]   loss: [-0.00107]
smpl: [0, 1]   trgt: [1]   out: [0.99931]   loss: [+0.00069]

running epoch: 00002048
=======================
smpl: [1, 0]   trgt: [1]   out: [0.99955]   loss: [+0.00045]
smpl: [1, 1]   trgt: [0]   out: [0.00031]   loss: [-0.00031]
smpl: [0, 0]   trgt: [0]   out: [0.00042]   loss: [-0.00042]
smpl: [0, 1]   trgt: [1]   out: [0.99973]   loss: [+0.00027]

running epoch: 00004096
=======================
smpl: [0, 1]   trgt: [1]   out: [0.99989]   loss: [+0.00011]
smpl: [1, 0]   trgt: [1]   out: [0.99981]   loss: [+0.00019]
smpl: [0, 0]   trgt: [0]   out: [0.00017]   loss: [-0.00017]
smpl: [1, 1]   trgt: [0]   out: [0.00013]   loss: [-0.00013]

running epoch: 00006789
=======================
smpl: [0, 1]   trgt: [1]   out: [0.99994]   loss: [+0.00006]
smpl: [1, 1]   trgt: [0]   out: [0.00007]   loss: [-0.00007]
smpl: [0, 0]   trgt: [0]   out: [0.00009]   loss: [-0.00009]
smpl: [1, 0]   trgt: [1]   out: [0.99990]   loss: [+0.00010]

Training SUCCESS ==> @epoch: 6789, @threshold: 0.000100, @learning rate: 0.050.
Training time: 2.904 ms (0.00 s).

==============================================
               hidden layer 000
==============================================
neuron 000 - [Bias: +0.75504]:
-----------------------------
+3.25593  -2.17802

neuron 001 - [Bias: +1.45101]:
-----------------------------
+1.16622  -0.78792

neuron 002 - [Bias: +1.48542]:
-----------------------------
+0.04718  +2.03290

neuron 003 - [Bias: +0.89466]:
-----------------------------
-0.98318  +1.12674

==============================================
               hidden layer 001
==============================================
neuron 000 - [Bias: +1.65301]:
-----------------------------
-0.99132  +0.27489  +1.04635  +0.51760

neuron 001 - [Bias: +0.99711]:
-----------------------------
-2.54549  -1.81254  +1.55231  +1.39599

neuron 002 - [Bias: +1.38551]:
-----------------------------
-1.47677  +1.04958  +1.16840  -0.01013

neuron 003 - [Bias: +0.83913]:
-----------------------------
+1.70833  -1.00825  +0.90038  +0.20590

==============================================
                 output layer
==============================================
neuron 000 - [Bias: +0.68840]:
-----------------------------
-1.89933  +3.46784  -1.86351  +1.32502
```

---

## Known Limitations & Future Ideas

- **Restart Overhead:** On plateau/divergence restarts, the network currently rebuilds its layer structures from scratch with new initial weights. Re-randomizing only the existing weight buffers in place would make restarts even cheaper.
- **Output & Workflow:** Results are currently printed to `std::cout` once after completion. Planned additions include an optional inspect-before-save workflow (and potentially a lightweight GUI) so users can review a successful run before persisting the weights.
- **Educational Focus:** Intended as a transparent, low-level implementation and learning/benchmarking project rather than a drop-in production serving engine.

---

## 👤 Author & Project Status

* **Author:** [Ibrahim Ibram](https://github.com/iibram)
* **Status:** Active Open-Source Project

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
