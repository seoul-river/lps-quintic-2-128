#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <string>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << "\n"; \
        exit(1); \
    } \
} while (0)

constexpr int BLOCK_THREADS = 256;
constexpr uint32_t SUB_STRIDE = 4096;  // Fixed slots per sub-bucket (avg target <= 2048)
constexpr uint32_t HASH_SIZE  = 8192;  // 32 KB shared-memory hash table (load <= 50%)
constexpr uint32_t HASH_MASK  = HASH_SIZE - 1;

__constant__ uint16_t c_inv_pow5[4096];

struct DupKey {
    uint32_t sub;
    uint32_t key32;
};

struct Candidate {
    uint32_t a;
    uint32_t b;
    uint64_t sum64;
};

struct u128 {
    uint64_t hi, lo;
};

// Exact 192-bit unsigned integer for host-side verification (handles sums up to 6.27e57)
struct u192 {
    uint64_t hi, mid, lo;
    bool operator==(const u192& o) const { return hi == o.hi && mid == o.mid && lo == o.lo; }
};

inline u128 mul64(uint64_t a, uint64_t b) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return {hi, lo};
}

inline u192 add192(u192 a, u192 b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t c1 = (lo < a.lo) ? 1ULL : 0ULL;
    uint64_t mid = a.mid + b.mid + c1;
    uint64_t c2 = (mid < a.mid || (c1 && mid == a.mid)) ? 1ULL : 0ULL;
    uint64_t hi = a.hi + b.hi + c2;
    return {hi, mid, lo};
}

inline u192 mul192_u64(u192 a, uint64_t b) {
    u128 p0 = mul64(a.lo, b);
    u128 p1 = mul64(a.mid, b);
    u128 p2 = mul64(a.hi, b);
    uint64_t lo = p0.lo;
    uint64_t mid = p0.hi + p1.lo;
    uint64_t c1 = (mid < p0.hi) ? 1ULL : 0ULL;
    uint64_t hi = p1.hi + p2.lo + c1;
    return {hi, mid, lo};
}

inline u192 pow5_exact_192(uint64_t x) {
    // Valid for x <= 4.29e9 (x^2 fits in u64 up to 4.29e9; at 10^40, x <= 10^8)
    uint64_t x2 = x * x;
    u128 x4 = mul64(x2, x2);
    return mul192_u64({0ULL, x4.hi, x4.lo}, x);
}

__host__ __device__ inline uint64_t pow5_64(uint64_t x) {
    uint64_t x2 = x * x;
    uint64_t x4 = x2 * x2;
    return x4 * x;
}

__host__ __device__ inline uint64_t mix64_fast(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ULL;
    k ^= k >> 31;
    return k;
}

__global__ void count_pairs_kernel(
    uint32_t r, uint32_t M, uint32_t num_b,
    const uint16_t* __restrict__ rem_b,
    const uint32_t* __restrict__ a_min_tbl,
    const uint32_t* __restrict__ a_max_tbl,
    uint32_t* __restrict__ first_a_out,
    uint32_t* __restrict__ counts_out)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_b) return;

    uint32_t lo = a_min_tbl[idx];
    uint32_t hi = a_max_tbl[idx];
    if (lo > hi) {
        first_a_out[idx] = 0;
        counts_out[idx] = 0;
        return;
    }

    uint32_t v = rem_b[idx];
    uint32_t u = (r >= v) ? (r - v) : (r + M - v);
    uint32_t a0 = c_inv_pow5[u];

    uint32_t rem_lo = lo % M;
    uint32_t delta = (a0 >= rem_lo) ? (a0 - rem_lo) : (a0 + M - rem_lo);
    uint32_t first_a = lo + delta;

    if (first_a > hi) {
        first_a_out[idx] = 0;
        counts_out[idx] = 0;
    } else {
        first_a_out[idx] = first_a;
        counts_out[idx] = (hi - first_a) / M + 1;
    }
}

__global__ void scatter_fixed_warp_kernel(
    uint32_t b_min, uint32_t num_b, uint32_t M, uint32_t shift,
    const uint32_t* __restrict__ first_a_arr,
    const uint32_t* __restrict__ counts,
    uint32_t* __restrict__ sub_counts,
    uint32_t* __restrict__ keys_scattered,
    uint32_t* __restrict__ overflow_flag)
{
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    if (warp_id >= num_b) return;

    uint32_t cnt = counts[warp_id];
    if (cnt == 0) return;

    uint64_t pb = pow5_64((uint64_t)(b_min + warp_id));
    uint32_t first_a = first_a_arr[warp_id];

    for (uint32_t k = lane; k < cnt; k += 32) {
        uint64_t a = (uint64_t)first_a + (uint64_t)k * M;
        uint64_t h = mix64_fast(pow5_64(a) + pb);
        uint32_t sub = (uint32_t)(h >> shift);
        uint32_t pos = atomicAdd(&sub_counts[sub], 1);
        if (pos < SUB_STRIDE) {
            keys_scattered[(size_t)sub * SUB_STRIDE + pos] = (uint32_t)h;
        } else {
            atomicMax(overflow_flag, pos + 1);
        }
    }
}

__global__ void block_hash_scan_kernel(
    uint32_t num_sub,
    const uint32_t* __restrict__ sub_counts,
    const uint32_t* __restrict__ keys_scattered,
    DupKey* __restrict__ dups,
    uint32_t* __restrict__ dup_count,
    uint32_t max_dups,
    uint32_t* __restrict__ sub_has_dup_bits,
    unsigned long long* __restrict__ band_pairs,
    unsigned long long* __restrict__ band_checksum)
{
    uint32_t sub = blockIdx.x;
    if (sub >= num_sub) return;

    uint32_t len = sub_counts[sub];
    if (len == 0) return;
    if (threadIdx.x == 0) {
        atomicAdd(band_pairs, (unsigned long long)len);
    }
    if (len == 1) {
        if (sub == 0 && threadIdx.x == 0) {
            uint32_t v = keys_scattered[0];
            atomicXor(band_checksum, (unsigned long long)v * 0x9e3779b97f4a7c15ULL);
        }
        return;
    }
    if (len > SUB_STRIDE) len = SUB_STRIDE;

    __shared__ uint32_t s_table[HASH_SIZE];
    __shared__ uint32_t s_xor;

    if (threadIdx.x == 0) s_xor = 0;
    #pragma unroll 4
    for (uint32_t i = threadIdx.x; i < HASH_SIZE; i += BLOCK_THREADS) {
        s_table[i] = 0U;
    }
    __syncthreads();

    size_t base = (size_t)sub * SUB_STRIDE;
    uint32_t local_xor = 0;

    for (uint32_t i = threadIdx.x; i < len; i += BLOCK_THREADS) {
        uint32_t raw = keys_scattered[base + i];
        if (sub == 0) local_xor ^= raw;

        uint32_t k = (raw == 0U) ? 1U : raw;
        uint32_t slot = (k ^ (k >> 13)) & HASH_MASK;

        while (true) {
            uint32_t old = atomicCAS(&s_table[slot], 0U, k);
            if (old == 0U) break;
            if (old == k) {
                atomicOr(&sub_has_dup_bits[sub >> 5], 1U << (sub & 31));
                uint32_t pos = atomicAdd(dup_count, 1);
                if (pos < max_dups) dups[pos] = {sub, k};
                break;
            }
            slot = (slot + 1U) & HASH_MASK;
        }
    }

    if (sub == 0) {
        atomicXor(&s_xor, local_xor);
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicXor(band_checksum, (unsigned long long)s_xor * 0x9e3779b97f4a7c15ULL);
        }
    }
}

__global__ void collect_candidates_warp_kernel(
    uint32_t b_min, uint32_t num_b, uint32_t M, uint32_t shift,
    const uint32_t* __restrict__ first_a_arr,
    const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ sub_has_dup_bits,
    const DupKey* __restrict__ dups, uint32_t n_dups,
    Candidate* __restrict__ cands, uint32_t* __restrict__ cand_count, uint32_t max_cands)
{
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    if (warp_id >= num_b) return;

    uint32_t cnt = counts[warp_id];
    if (cnt == 0) return;

    uint32_t b = b_min + warp_id;
    uint64_t pb = pow5_64((uint64_t)b);
    uint32_t first_a = first_a_arr[warp_id];

    for (uint32_t k = lane; k < cnt; k += 32) {
        uint64_t a = (uint64_t)first_a + (uint64_t)k * M;
        uint64_t sum = pow5_64(a) + pb;
        uint64_t h = mix64_fast(sum);
        uint32_t sub = (uint32_t)(h >> shift);
        if ((sub_has_dup_bits[sub >> 5] >> (sub & 31)) & 1U) {
            uint32_t raw = (uint32_t)h;
            uint32_t key32 = (raw == 0U) ? 1U : raw;
            for (uint32_t i = 0; i < n_dups; ++i) {
                if (dups[i].sub == sub && dups[i].key32 == key32) {
                    uint32_t pos = atomicAdd(cand_count, 1);
                    if (pos < max_cands) {
                        cands[pos] = {(uint32_t)a, b, sum};
                    }
                    break;
                }
            }
        }
    }
}

void verify_candidates_on_host(std::vector<Candidate>& cands, uint32_t& exact_64_dups) {
    std::sort(cands.begin(), cands.end(), [](const Candidate& x, const Candidate& y) {
        return x.sum64 < y.sum64;
    });

    for (size_t i = 0; i < cands.size(); ) {
        size_t j = i + 1;
        while (j < cands.size() && cands[j].sum64 == cands[i].sum64) ++j;
        if (j - i > 1) {
            for (size_t p = i; p < j; ++p) {
                for (size_t q = p + 1; q < j; ++q) {
                    uint32_t a = cands[p].a, b = cands[p].b;
                    uint32_t c = cands[q].a, d = cands[q].b;
                    if (!((a == c && b == d) || (a == d && b == c))) {
                        exact_64_dups++;
                        u192 lhs = add192(pow5_exact_192(a), pow5_exact_192(b));
                        u192 rhs = add192(pow5_exact_192(c), pow5_exact_192(d));
                        if (lhs == rhs) {
                            std::cout << "\n*** LPS COUNTEREXAMPLE FOUND! *** "
                                      << a << "^5 + " << b << "^5 == "
                                      << c << "^5 + " << d << "^5\n\n";
                            std::ofstream out("lps_counterexample.txt", std::ios::app);
                            out << a << "^5 + " << b << "^5 == " << c << "^5 + " << d << "^5\n";
                        }
                    }
                }
            }
        }
        i = j;
    }
}

void run_band_gpu(double S_MIN, double S_MAX, uint32_t M) {
    uint32_t b_min = (uint32_t)std::max(1.0, std::floor(std::pow(S_MIN / 2.0, 0.2)) - 10.0);
    uint32_t b_max = (uint32_t)(std::ceil(std::pow(S_MAX, 0.2)) + 10.0);
    uint32_t num_b = b_max - b_min + 1;

    std::vector<uint16_t> h_rem_b(num_b);
    std::vector<uint32_t> h_a_min(num_b), h_a_max(num_b);
    uint64_t est_pairs = 0;

    for (uint32_t b = b_min; b <= b_max; ++b) {
        uint64_t bm = b % M;
        uint64_t b2 = (bm * bm) % M;
        uint64_t b4 = (b2 * b2) % M;
        h_rem_b[b - b_min] = (uint16_t)((b4 * bm) % M);

        double b5 = std::pow((double)b, 5.0);
        double lo_d = S_MIN - b5;
        double hi_d = S_MAX - b5;
        uint32_t lo = (lo_d > 0.0) ? (uint32_t)std::max(1.0, std::floor(std::pow(lo_d, 0.2)) - 10.0) : 1;
        uint32_t hi = (hi_d > 0.0) ? (uint32_t)std::min((double)b, std::ceil(std::pow(hi_d, 0.2)) + 10.0) : 0;
        if (lo > hi) {
            h_a_min[b - b_min] = 1;
            h_a_max[b - b_min] = 0;
        } else {
            h_a_min[b - b_min] = lo;
            h_a_max[b - b_min] = hi;
            est_pairs += (hi - lo + 1);
        }
    }

    uint64_t avg_bucket_pairs = (est_pairs / M) + 100000;

    uint32_t sub_bits = 12;
    while ((avg_bucket_pairs >> sub_bits) > 2048 && sub_bits < 18) {
        sub_bits++;
    }
    uint32_t num_sub = 1U << sub_bits;
    uint32_t shift = 64 - sub_bits;
    size_t scatter_elems = (size_t)num_sub * SUB_STRIDE;
    double scatter_mb = (double)scatter_elems * sizeof(uint32_t) / (1024.0 * 1024.0);

    std::cout << "------------------------------------------------------------\n";
    std::cout << "Band: " << std::scientific << std::setprecision(4)
              << S_MIN << " to " << S_MAX << std::fixed << "\n";
    std::cout << "b in [" << b_min << ", " << b_max << "] (" << num_b
              << " values) | M = " << M << " | Sub-buckets = " << num_sub << "\n";
    std::cout << "Est. pairs: ~" << std::setprecision(2) << (est_pairs / 1e9)
              << "B | Avg/bucket: " << (avg_bucket_pairs / 1e6) << "M | Scatter buf: "
              << scatter_mb << " MB\n";

    uint32_t *d_keys_scattered, *d_a_min, *d_a_max, *d_first_a, *d_counts;
    uint32_t *d_sub_counts, *d_sub_has_dup_bits;
    uint32_t *d_dup_count, *d_cand_count, *d_overflow_flag;
    uint16_t *d_rem_b;
    unsigned long long *d_band_pairs, *d_band_checksum;
    DupKey   *d_dups;
    Candidate *d_cands;

    const uint32_t MAX_DUPS = 4096;
    const uint32_t MAX_CANDS = 16384;
    uint32_t bitset_words = (num_sub + 31) / 32;

    CUDA_CHECK(cudaMalloc(&d_rem_b, num_b * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_a_min, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_a_max, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_first_a, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_counts, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sub_counts, num_sub * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sub_has_dup_bits, bitset_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_keys_scattered, scatter_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dups, MAX_DUPS * sizeof(DupKey)));
    CUDA_CHECK(cudaMalloc(&d_dup_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_cands, MAX_CANDS * sizeof(Candidate)));
    CUDA_CHECK(cudaMalloc(&d_cand_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_overflow_flag, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_band_pairs, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_band_checksum, sizeof(unsigned long long)));

    CUDA_CHECK(cudaMemcpy(d_rem_b, h_rem_b.data(), num_b * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_min, h_a_min.data(), num_b * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_max, h_a_max.data(), num_b * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_band_pairs, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_band_checksum, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_overflow_flag, 0, sizeof(uint32_t)));

    auto t0 = std::chrono::steady_clock::now();
    uint32_t total_64_dups = 0;

    int threads = 256;
    int blocks_b = (num_b + threads - 1) / threads;
    int warps_per_block = threads / 32;
    int blocks_warps = (num_b + warps_per_block - 1) / warps_per_block;

    for (uint32_t r = 0; r < M; ++r) {
        count_pairs_kernel<<<blocks_b, threads>>>(
            r, M, num_b, d_rem_b, d_a_min, d_a_max, d_first_a, d_counts);

        CUDA_CHECK(cudaMemsetAsync(d_sub_counts, 0, num_sub * sizeof(uint32_t)));
        scatter_fixed_warp_kernel<<<blocks_warps, threads>>>(
            b_min, num_b, M, shift, d_first_a, d_counts,
            d_sub_counts, d_keys_scattered, d_overflow_flag);

        CUDA_CHECK(cudaMemsetAsync(d_dup_count, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemsetAsync(d_sub_has_dup_bits, 0, bitset_words * sizeof(uint32_t)));
        block_hash_scan_kernel<<<num_sub, BLOCK_THREADS>>>(
            num_sub, d_sub_counts, d_keys_scattered,
            d_dups, d_dup_count, MAX_DUPS, d_sub_has_dup_bits,
            d_band_pairs, d_band_checksum);

        uint32_t h_dup_count = 0;
        CUDA_CHECK(cudaMemcpy(&h_dup_count, d_dup_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        if (h_dup_count > 0) {
            uint32_t n_dups = std::min(h_dup_count, MAX_DUPS);
            CUDA_CHECK(cudaMemsetAsync(d_cand_count, 0, sizeof(uint32_t)));
            collect_candidates_warp_kernel<<<blocks_warps, threads>>>(
                b_min, num_b, M, shift, d_first_a, d_counts,
                d_sub_has_dup_bits, d_dups, n_dups, d_cands, d_cand_count, MAX_CANDS);

            uint32_t h_cand_count = 0;
            CUDA_CHECK(cudaMemcpy(&h_cand_count, d_cand_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (h_cand_count > 1) {
                uint32_t n_copy = std::min(h_cand_count, MAX_CANDS);
                std::vector<Candidate> h_cands(n_copy);
                CUDA_CHECK(cudaMemcpy(h_cands.data(), d_cands, n_copy * sizeof(Candidate), cudaMemcpyDeviceToHost));
                verify_candidates_on_host(h_cands, total_64_dups);
            }
        }

        if ((r + 1) % 300 == 0 || (r + 1) == M) {
            unsigned long long cur_pairs = 0;
            CUDA_CHECK(cudaMemcpy(&cur_pairs, d_band_pairs, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - t0).count();
            double rate = (double)cur_pairs / std::max(dt, 1e-6);
            double pct = 100.0 * (r + 1) / M;
            std::cout << std::fixed << std::setprecision(1)
                      << "  ..." << std::setw(5) << pct << "% (" << (r + 1) << "/" << M
                      << ") | " << (cur_pairs / 1e9) << "B pairs | "
                      << (rate / 1e9) << "B/sec | " << dt << "s\n";
        }
    }

    uint32_t h_overflow = 0;
    CUDA_CHECK(cudaMemcpy(&h_overflow, d_overflow_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_overflow > 0) {
        std::cerr << "ERROR: Sub-bucket overflow (" << h_overflow << " > " << SUB_STRIDE
                  << "). Band NOT logged—increase M or reduce step_size!\n";
        exit(1);
    }

    unsigned long long total_checked = 0, band_checksum = 0;
    CUDA_CHECK(cudaMemcpy(&total_checked, d_band_pairs, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&band_checksum, d_band_checksum, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Band DONE! " << total_checked << " pairs in "
              << std::fixed << std::setprecision(2) << dt << "s ("
              << (total_checked / dt / 1e9) << "B pairs/sec) | 64-bit hash dups: "
              << total_64_dups << " | chk=0x" << std::hex << band_checksum << std::dec << "\n";

    std::ofstream log("lps_cuda_progress.log", std::ios::app);
    log << "DONE [" << std::scientific << std::setprecision(4) << S_MIN << ", " << S_MAX
        << "] | pairs=" << total_checked << " | time=" << std::fixed << std::setprecision(2)
        << dt << "s (" << (total_checked / dt / 1e9) << "B/s) | chk=0x"
        << std::hex << band_checksum << std::dec << " | v5_192 M=" << M << "\n";

    cudaFree(d_rem_b); cudaFree(d_a_min); cudaFree(d_a_max);
    cudaFree(d_first_a); cudaFree(d_counts); cudaFree(d_sub_counts);
    cudaFree(d_sub_has_dup_bits); cudaFree(d_keys_scattered);
    cudaFree(d_dups); cudaFree(d_dup_count); cudaFree(d_cands);
    cudaFree(d_cand_count); cudaFree(d_overflow_flag);
    cudaFree(d_band_pairs); cudaFree(d_band_checksum);
}

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "=== CUDA LPS FRONTIER HUNTER v5_192 (192-bit Exact + Auto-Scale) ===\n";
    std::cout << "GPU: " << prop.name << " (" << (prop.totalGlobalMem / (1024 * 1024)) << " MB VRAM)\n\n";

    // Usage: lps_cuda_v5_192.exe [start_bound] [M] [step_size (0 = auto)] [target_stop]
    double current_start = (argc >= 2) ? std::stod(argv[1]) : 1.0000e38;
    uint32_t M           = (argc >= 3) ? (uint32_t)std::stoul(argv[2]) : 1499;
    double step_size     = (argc >= 4) ? std::stod(argv[3]) : 0.0;
    double target_stop   = (argc >= 5) ? std::stod(argv[4]) : 1.0000e40;

    if (M >= 4096 || (M - 1) % 5 == 0) {
        std::cerr << "Error: M must be a prime < 4096 with 5 not dividing (M - 1).\n";
        return 1;
    }

    std::vector<uint16_t> h_inv_pow5(M, 0);
    for (uint32_t x = 0; x < M; ++x) {
        uint64_t x2 = ((uint64_t)x * x) % M;
        uint64_t x4 = (x2 * x2) % M;
        uint32_t rem = (uint32_t)((x4 * x) % M);
        h_inv_pow5[rem] = (uint16_t)x;
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_inv_pow5, h_inv_pow5.data(), M * sizeof(uint16_t)));

    while (current_start < target_stop) {
        // Auto-scale targets ~150B pairs/band (~100M/bucket at M=1499 -> 65,536 sub-buckets, 1.0 GB)
        double band_step = (step_size > 0.0)
            ? step_size
            : (7.89e11 * std::pow(current_start, 0.6));
        double next_end = std::min(current_start + band_step, target_stop);
        run_band_gpu(current_start, next_end, M);
        current_start = next_end;
    }

    std::cout << "\n=== TARGET REACHED: " << std::scientific << target_stop << " ===\n";
    return 0;
}