# Exhaustive GPU Search for $a^5 + b^5 = c^5 + d^5$ up to $2^{128}$

This repo contains an exhaustive CUDA search for nontrivial positive integer solutions to the Lander–Parkin–Selfridge (LPS) quintic equation:

$$a^5 + b^5 = c^5 + d^5, \qquad \{a, b\} \neq \{c, d\}$$

No solutions were found up to $a^5 + b^5 \le 2^{128} \approx 3.4028 \times 10^{38}$ (OEIS [A046881](https://oeis.org/A046881)), pushing the previous $2^{120}$ lower bound by **$256\times$**.

I also included a Lean 4 formalization that connects this $2^{128}$ search bound to explicit constants in the truncated 4-term Vojta conjecture.

---

## Results

| Metric | Value |
| :--- | :--- |
| **Range Checked** | $[2^{120},\; 2^{128}]$ (continuing from the prior $2^{120}$ bound) |
| **New Lower Bound** | $a(5) > 2^{128} = 340{,}282{,}366{,}920{,}938{,}463{,}463{,}374{,}607{,}431{,}768{,}211{,}456$ |
| **Hardware** | NVIDIA RTX 5070 (12 GB) *(early bands ran on a GTX 1650)* |
| **Speed** | **8.38B** pairs/sec avg on `v5_192` (peak **8.97B/s**), **5.73B/s** avg on `v5` (peak **10.80B/s**), **4.80B/s** overall |
| **Total Pairs Checked** | **1,096.83 trillion** (`1,096,825,681,630,265`) |
| **Total GPU Time** | **63.50 hours** |
| **Counterexamples Found** | **0** |

---

## Repo Layout

```text
.
├── src/
│   ├── lps_cuda_v5_192.cu          # Main 192-bit CUDA solver
│   └── legacy/
│       ├── lps_cuda_v1.cu          # Early GTX 1650 bands (64-bit CUB radix sort)
│       └── lps_cuda_v5.cu          # 128-bit RTX 5070 bands (fixed-stride + shared hash)
├── lean/
│   ├── LpsConditional/Basic.lean   # Lean 4 / Mathlib conditional reduction
│   ├── lakefile.toml
│   └── lean-toolchain
├── scripts/
│   ├── verify_log.py               # Gap-checker and summary script
│   └── clean_log.py                # Sorts, deduplicates, and tags legacy bands
└── logs/
    └── lps_cuda_progress_clean.log # Full band-by-band log with checksums
```

---

## How `v5_192` Works (`src/lps_cuda_v5_192.cu`)

Full GPU radix sorting hits a memory-bandwidth wall pretty quickly at this scale, so `v5_192` splits each sum band $[S_{\min}, S_{\max}]$ into $M = 1499$ residue classes modulo $M$ (since $5 \nmid (M - 1)$, $x \mapsto x^5 \bmod M$ is a bijection):

1. **Modular Partitioning:** For a given residue $r \in [0, M)$ and value of $b$, any $a \le b$ with $a^5 + b^5 \equiv r \pmod M$ sits in an arithmetic progression of stride $M$. The starting offset is pulled from a constant-memory inverse table (`c_inv_pow5`).
2. **Fixed-Stride Scatter:** Warps stream $(a, b)$ pairs, mix $a^5 + b^5 \bmod 2^{64}$ with a 64-bit hash, and scatter 32-bit key suffixes into L2-friendly fixed-stride sub-buckets (`SUB_STRIDE = 4096`). An atomic overflow check aborts the run if any sub-bucket ever fills up.
3. **Shared-Memory Hash Scan:** Each CUDA block scans one sub-bucket using a 32 KB shared-memory hash table (`HASH_SIZE = 8192`, $\le 50\%$ load factor) to catch 64-bit hash collisions in a single pass.
4. **192-Bit Host Verification:** Whenever a bucket has a collision, a second warp pass collects the candidate $(a, b)$ pairs and checks them on the CPU in exact 192-bit unsigned arithmetic (`u192`, good up to $6.27 \times 10^{57}$). This filters out hash false positives and avoids any 128-bit overflow issues near $2^{128}$.
5. **Auto-Scaling Bands:** Passing `step_size = 0` scales each band as $S^{3/5}$ to keep ~150B pairs per band (~100M per bucket) as fifth powers get sparser.

---

## Running & Verifying

### 1. Audit the Search Log (`scripts/verify_log.py`)
Checks contiguous gap-free coverage from $2^{120}$ past $2^{128}$, sums pair counts and GPU time, and compares the logged total against the exact analytical integral $\frac{\Gamma(6/5)^2}{2\,\Gamma(7/5)}(S_1^{2/5} - S_0^{2/5})$:
```bash
python scripts/verify_log.py logs/lps_cuda_progress_clean.log
```

### 2. Clean / Sort Raw Logs (`scripts/clean_log.py`)
Sorts bands by start bound, removes exact duplicates (keeping the newer solver version), and tags untagged legacy GTX 1650 lines. Writes to a new file without modifying the input:
```bash
python scripts/clean_log.py <raw_log_path> <output_clean_log_path>
# Example:
python scripts/clean_log.py lps_cuda_progress.log logs/lps_cuda_progress_clean.log
```

### 3. Build and Run the CUDA Solver (`src/lps_cuda_v5_192.cu`)
```bash
nvcc -O3 -arch=native -std=c++17 src/lps_cuda_v5_192.cu -o lps_cuda_v5_192
```

**CLI usage:**
```bash
./lps_cuda_v5_192 <S_start> <M> <step_size> <S_end>
```
- `S_start`, `S_end`: Sum range $[S_{\min}, S_{\max}]$ (scientific notation supported).
- `M`: Prime modulus with $5 \nmid (M - 1)$ (e.g., `1499` or `1489`).
- `step_size`: Fixed band width, or `0` to auto-scale each band to ~150B pairs.

**Quick single-band spot-check (~13s on RTX 5070, different modulus `M = 1489`):**
```bash
./lps_cuda_v5_192 2.4222e36 1489 5.0e33 2.4272e36
```

**Full sweep ($2^{120} \to 2^{128}$):**
```bash
./lps_cuda_v5_192 1.3292279957849159e36 1499 0 3.4028236692093847e38
```

*(Note: `src/legacy/lps_cuda_v5.cu` and `src/legacy/lps_cuda_v1.cu` compile with the same `nvcc` command; `v5` takes the same `<S_start> <M> <step_size> <S_end>` arguments for reproducing early RTX 5070 checksums.)*

### Verification Summary
- **Zero Gaps & Global Integral Check:** `verify_log.py` confirms continuous coverage from `1.3292e+36` to `3.4029e+38` with zero gaps. The logged total (`1,096.83T`) matches the exact analytical integral (`1,095.14T`) with the expected `+0.154%` margin from per-band `±10` safety padding and 2 overlapping bands.
- **Self-Test:** To make sure the detection pipeline actually works end-to-end, I ran a test build on `[1.3292e+36, 1.3302e+36]` that forced a match on the first real 64-bit hash collision reaching the CPU. It triggered the console alert and wrote to `lps_counterexample.txt` as expected.
- **Different-Modulus Cross-Check:** Re-ran `[2.4222e+36, 2.4272e+36]` with `v5_192` using `M = 1489` instead of `1499`. It returned the exact same pair count (`140,334,891,820`) as the original `v5` (`M = 1499`) run.
- **Independent Verification & Log Precision:** Band endpoints in `lps_cuda_progress_clean.log` are formatted to 4 decimal places (`%.4e`) for readability, while `v5_192` advances `current_start = next_end` internally in full 64-bit `double` precision with zero gaps.
  - On **exact-bound bands** (e.g., `[2.4222e+36, 2.4272e+36]`), `pairs=` can be checked to the exact single pair via an independent CPU count or a different prime modulus (`M = 1489`).
  - On **auto-scaled bands** (`[5.1447e+37, 3.4029e+38]`), recounting directly from the rounded `%.4e` text introduces ±1–2% endpoint quantization noise (both positive and negative), while re-running `v5_192` from `5.1447e+37` with `step_size = 0` deterministically reproduces every band's exact `pairs=` and `chk=` checksum.

### Solver Provenance (Reproducing Checksums)

Every version checks the same $(a, b)$ pairs in a given band, but the `chk=` checksum formula changed between `v1` and `v5`. If you want to reproduce a specific band's checksum from `logs/lps_cuda_progress_clean.log`:

| Range | Solver | Hardware | Notes |
| :--- | :--- | :--- | :--- |
| `[1.3292e+36, 1.5672e+36]` | `src/legacy/lps_cuda_v1.cu` | GTX 1650 | Initial bands (`M = 1009`, `613`) |
| `[1.5672e+36, 5.1447e+37]` | `src/legacy/lps_cuda_v5.cu` | RTX 5070 | Fixed-stride scatter + shared hash (`M = 1499`) |
| `[5.1447e+37, 3.4029e+38]` | `src/lps_cuda_v5_192.cu` | RTX 5070 | 192-bit host verifier + auto-scaling (`M = 1499`) |

---

## Lean 4 Conditional Reduction (`lean/LpsConditional/Basic.lean`)

`Basic.lean` is a sorry-free Lean 4 (Mathlib) formalization proving `LPS5.lps5_conditional_from_2_128`.

It checks the algebra showing that **if**:
1. **Explicit 4-Term Vojta (`ExplicitVojta4 Z ε K`):** For some $0 < \varepsilon < \tfrac{1}{4}$ and $K > 0$, the truncated 4-term Vojta inequality holds outside an exceptional locus `Z` (which absorbs proper Zariski-closed subsets like the Browkin–Brzeziński curve $x_3^3 = -27 x_1 x_2 x_4$),
2. **Off-Locus (`hOffZ`):** No nontrivial primitive solution to $a^5 + b^5 = c^5 + d^5$ lies on `Z`,
3. **Constant Bound (`hBound`):** $2 K^{5 / (1 - 4\varepsilon)} \le 2^{128}$ (e.g., $K(0.05) \le 1.31 \times 10^6$ or $K(0.10) \le 3.87 \times 10^4$), and
4. **Search Frontier (`ExhaustiveSearchCleared`):** No nontrivial primitive solution exists with $a^5 + b^5 \le 2^{128}$,

**then** $a^5 + b^5 = c^5 + d^5$ has **no nontrivial positive integer solutions**.

> **Note:** `ExhaustiveSearchCleared` is passed in as an external hypothesis—Lean checks the reduction from explicit Vojta constants to the $2^{128}$ bound, not the CUDA code or GPU execution itself.

### Build Locally
```bash
cd lean
lake exe cache get
lake build
```
Compiles cleanly with only standard axioms:
```text
'LPS5.lps5_conditional_from_2_128' depends on axioms: [propext, Classical.choice, Quot.sound]
```

---

## Acknowledgments

AI tools (Gemini) were used to assist with CUDA optimization, Lean 4 formalization, and documentation. All computations, self-tests, cross-checks, and Lean builds were run and independently verified by the author.

---

## License

Apache License 2.0. See `LICENSE` for details.
