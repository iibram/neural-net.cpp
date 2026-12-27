<p align="center">
  <img src="res/showcases/cover(AI_gen).jpeg" alt="Console Output Showcase">
</p>

# neural-net.cpp

![C++](https://img.shields.io/badge/C++_20%2F23-003A88?style=&logo=cplusplus&logoColor=white) ![License](https://img.shields.io/badge/MIT_License-242488) ![Purpose](https://img.shields.io/badge/Educational-orange) ![Category](https://img.shields.io/badge/Neural_Net-00B4D8) ![Dependencies](https://img.shields.io/badge/Zero_Dependencies-teal) ![Dependencies](https://img.shields.io/badge/SIMD_Accelerated-142850) ![OS](https://img.shields.io/badge/Windows%20%26%20Linux-purple)

A minimalist, zero-dependency C++23 feedforward engine written from scratch.
No PyTorch, no Python runtime, no heavy ML frameworks - just the core network, built for zero-alloc restarts, deterministic state, and fast execution.

> **Scope:** `neural-net.cpp` is intentionally *just* the network. You provide a `.ini` definition and CLI hyperparameters; it trains, reports progress, and outputs the final weights and biases.

---

## Features & Engineering Highlights

- **Flat, SIMD-Friendly Memory Layout:** Each `Layer` (`struct`) stores its state (`weights`, `bias`, `z`, `avg_loss`) in contiguous 1D `std::vector<T>` buffers. Both `pass_forward()` and `back_prop()` operate across entire layers at once to keep memory access predictable and auto-vectorization-friendly.
- **Zero-Alloc In-Place Restarts & Iterative Loop:** Automatic stagnation and divergence detection (flat plateaus or sharp loss spikes with epoch-to-epoch delta `>= 0.5f`) triggers an iterative restart loop without recursion or layer reallocation. Existing `bias`, `z`, and `avg_loss` buffers are reset in place, `weights` are re-seeded via `Layer::reset_values()`, and `oss_` is cleared while keeping `.ini` data resident.
- **Deterministic Bitmask State:** Boolean training flags are consolidated into a single `uint8_t state_` bitmask with named `constexpr` flags (`SUCCESS`, `RESTART`, `STAGNANT`, `LOG_OSS`, `FULL_OUT`), preserving `FULL_OUT` across resets and clearing transient bits cleanly.
- **End-to-End Restart Timing:** `t_start_` is stored as a member and captured only on the initial run (gated by `restart_count_`), so the final summary reports total elapsed time across all restarts rather than only the last attempt.
- **Lightweight Custom PRNG (`RandomDevice::LFSR`):** Replaced the heavy `std::random_device` + `std::mt19937` stack (~2.5–5 KB state depending on platform) with a 16-byte custom Linear-Feedback Shift Register (LFSR). It satisfies C++'s uniform random bit generator requirements so it plugs straight into `<random>` utilities like `std::shuffle()`.
- **Custom `fast_abs()`:** Lightweight floating-point absolute value helper to avoid unnecessary overhead in hot loops.
- **`.ini`-Driven Configuration:** Network topology, training samples, and targets are parsed once from a single `.ini` file and kept in memory across runs.
- **Low-Overhead Buffered Logging:** To avoid I/O bottlenecks inside the training loop, logs are buffered into a single stream (`oss_`) and flushed once at the end. Only key epochs are recorded: **Epoch 1**, **powers of two starting at 2¹⁰ (1024)**, and **the success epoch + 1**.

---

## Training & Convergence Behavior

A training run succeeds as soon as an epoch's maximum loss drops below the user-defined `THRESHOLD` (`max_loss < THRESHOLD`).

> **Note on output values:** Because detailed metrics are collected on the epoch immediately following the success condition (`success_epoch + 1`), the final logged `max_loss` may occasionally equal `THRESHOLD` even though the stopping criterion was already satisfied.

On success, the program performs a single deduplicated final dump containing the total elapsed time, training summary, and learned **weights and biases**.

---

## Benchmarks

Reference snapshot (restart-free runs only; per-epoch throughput depends heavily on network topology and sample count).

| Metric / Setup | Value |
| :--- | :--- |
| **CPU** | AMD Ryzen 7 5800X (8C/16T) |
| **RAM** | (4x8) 32 GB DDR-4 3600 MHz  |
| **OS / Environment** | Windows (MSYS2 `clang64`) |
| **Compiler** | Clang 23.1.8 (`x86_64-w64-windows-gnu`, POSIX threads) |
| **Flags** | `-O3 -march=native` |
| **Workload** | `XORGate.ini` (`2 - 4 - 4 - 1`), args: `22 0.000001 0.05` |
| **Throughput** | ~416 ns/epoch (averaged across restart-free runs) |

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
$ ./build/bin/neural-net.cpp.exe XORGate.ini 22 0.0001 0.05

running epoch: 00000001
=======================
smpl: [1, 0]   trgt: [1]   out: [0.48631]   loss: [+0.51369]
smpl: [0, 1]   trgt: [1]   out: [0.28669]   loss: [+0.71331]
smpl: [1, 1]   trgt: [0]   out: [0.39564]   loss: [-0.39564]
smpl: [0, 0]   trgt: [0]   out: [0.46427]   loss: [-0.46427]

running epoch: 00001024
=======================
smpl: [0, 0]   trgt: [0]   out: [0.00035]   loss: [-0.00035]
smpl: [0, 1]   trgt: [1]   out: [0.99915]   loss: [+0.00085]
smpl: [1, 0]   trgt: [1]   out: [0.99953]   loss: [+0.00047]
smpl: [1, 1]   trgt: [0]   out: [0.00091]   loss: [-0.00091]

running epoch: 00002048
=======================
smpl: [1, 1]   trgt: [0]   out: [0.00036]   loss: [-0.00036]
smpl: [1, 0]   trgt: [1]   out: [0.99982]   loss: [+0.00018]
smpl: [0, 0]   trgt: [0]   out: [0.00014]   loss: [-0.00014]
smpl: [0, 1]   trgt: [1]   out: [0.99960]   loss: [+0.00040]

running epoch: 00004096
=======================
smpl: [0, 0]   trgt: [0]   out: [0.00006]   loss: [-0.00006]
smpl: [0, 1]   trgt: [1]   out: [0.99983]   loss: [+0.00017]
smpl: [1, 0]   trgt: [1]   out: [0.99992]   loss: [+0.00008]
smpl: [1, 1]   trgt: [0]   out: [0.00015]   loss: [-0.00015]

running epoch: 00006546
=======================
smpl: [1, 1]   trgt: [0]   out: [0.00009]   loss: [-0.00009]
smpl: [0, 1]   trgt: [1]   out: [0.99990]   loss: [+0.00010]
smpl: [1, 0]   trgt: [1]   out: [0.99996]   loss: [+0.00004]
smpl: [0, 0]   trgt: [0]   out: [0.00003]   loss: [-0.00003]

Training SUCCESS ==> @epoch: 6546, @threshold: 0.000100, @learning rate: 0.050.
Training time: 2.731 ms (0.00 s), @speed: 417 ns/epoch.


==============================================
               hidden layer 000
==============================================
neuron 000 - [Bias: +0.01341]:
-----------------------------
+2.35101  -0.01343

neuron 001 - [Bias: +1.64493]:
-----------------------------
-1.64493  -1.64495

neuron 002 - [Bias: +0.09979]:
-----------------------------
+2.14079  -2.24064

neuron 003 - [Bias: +1.13635]:
-----------------------------
+0.51714  +0.82973

==============================================
               hidden layer 001
==============================================
neuron 000 - [Bias: +1.50800]:
-----------------------------
-1.65176  -1.53365  +2.10839  +0.95659

neuron 001 - [Bias: +0.59763]:
-----------------------------
+1.51817  +1.78758  -1.44065  +0.17580

neuron 002 - [Bias: +1.11743]:
-----------------------------
-0.66014  +1.39604  -0.98100  -0.56837

neuron 003 - [Bias: +1.05801]:
-----------------------------
+0.05784  +0.52249  -0.00077  -0.72154

==============================================
                 output layer
==============================================
neuron 000 - [Bias: +1.32324]:
-----------------------------
+2.97348  -2.31971  -1.19909  -0.71687
```

---

## Known Limitations & Future Ideas

- **Output & Workflow:** Results are currently printed to `std::cout` once after completion. Planned additions include an optional inspect-before-save workflow (and potentially a lightweight GUI) so users can review a successful run before persisting the weights.
- **Educational Focus:** Intended as a transparent, low-level implementation and learning/benchmarking project rather than a drop-in production serving engine.

---

## 👤 Author & Project Status

- **Author:** [Ibrahim Ibram](https://github.com/iibram)
- **Status:** Active Open-Source Project

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
