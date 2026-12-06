#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <iostream>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cmath>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << "\n"; \
        exit(1); \
    } \
} while (0)

// Exact 128-bit unsigned integer for host-side verification (handles sums up to 3.4e38)
struct u128 {
    uint64_t hi, lo;
    bool operator==(const u128& o) const { return hi == o.hi && lo == o.lo; }
};

inline u128 add128(u128 a, u128 b) {
    uint64_t lo = a.lo + b.lo;
    uint64_t hi = a.hi + b.hi + (lo < a.lo ? 1ULL : 0ULL);
    return {hi, lo};
}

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

inline u128 mul128_u64(u128 a, uint64_t b) {
    u128 lo_part = mul64(a.lo, b);
    uint64_t hi_part = a.hi * b;
    return {lo_part.hi + hi_part, lo_part.lo};
}

inline u128 pow5_exact(uint64_t x) {
    uint64_t x2 = x * x;
    u128 x4 = mul64(x2, x2);
    return mul128_u64(x4, x);
}

// Device binary search (lower_bound / upper_bound)
__device__ inline uint32_t dev_lower_bound(const uint32_t* arr, uint32_t lo, uint32_t hi, uint32_t val) {
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ inline uint32_t dev_upper_bound(const uint32_t* arr, uint32_t lo, uint32_t hi, uint32_t val) {
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Pass 1: Count pairs for each b in [b_min, b_max] for bucket r
__global__ void count_pairs_kernel(
    uint32_t r, uint32_t M, uint32_t b_min, uint32_t num_b,
    const uint16_t* __restrict__ rem_b,
    const uint32_t* __restrict__ a_min_tbl,
    const uint32_t* __restrict__ a_max_tbl,
    const uint32_t* __restrict__ ga_data,
    const uint32_t* __restrict__ ga_off,
    uint32_t* __restrict__ start_idx_out,
    uint32_t* __restrict__ counts_out)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_b) return;

    uint32_t lo = a_min_tbl[idx];
    uint32_t hi = a_max_tbl[idx];
    if (lo > hi) {
        start_idx_out[idx] = 0;
        counts_out[idx] = 0;
        return;
    }

    uint32_t v = rem_b[idx];
    uint32_t u = (r >= v) ? (r - v) : (r + M - v);
    uint32_t g_lo = ga_off[u];
    uint32_t g_hi = ga_off[u + 1];

    uint32_t s = dev_lower_bound(ga_data, g_lo, g_hi, lo);
    uint32_t e = dev_upper_bound(ga_data, s, g_hi, hi);

    start_idx_out[idx] = s;
    counts_out[idx] = e - s;
}

// Pass 2: Generate uint64_t sums directly into flat GPU array
__global__ void generate_sums_kernel(
    uint32_t b_min, uint32_t num_b,
    const uint64_t* __restrict__ p5_64,
    const uint32_t* __restrict__ ga_data,
    const uint32_t* __restrict__ start_idx,
    const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ offsets,
    uint64_t* __restrict__ keys_out)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_b) return;

    uint32_t cnt = counts[idx];
    if (cnt == 0) return;

    uint32_t b = b_min + idx;
    uint64_t pb = p5_64[b];
    uint32_t s = start_idx[idx];
    uint32_t out = offsets[idx];

    for (uint32_t k = 0; k < cnt; ++k) {
        uint32_t a = ga_data[s + k];
        keys_out[out + k] = p5_64[a] + pb;
    }
}

// Pass 3: Scan sorted keys for any adjacent duplicate 64-bit hashes
__global__ void find_duplicates_kernel(
    uint32_t num_pairs,
    const uint64_t* __restrict__ sorted_keys,
    uint64_t* __restrict__ dup_hashes,
    uint32_t* __restrict__ dup_count,
    uint32_t max_dups)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx + 1 >= num_pairs) return;

    uint64_t val = sorted_keys[idx];
    if (val == sorted_keys[idx + 1]) {
        uint32_t pos = atomicAdd(dup_count, 1);
        if (pos < max_dups) {
            dup_hashes[pos] = val;
        }
    }
}

// Rare CPU recovery: only called when a 64-bit hash collision occurs
void verify_collision_on_host(
    uint64_t target_hash, uint32_t r, uint32_t M,
    uint32_t b_min, uint32_t num_b,
    const std::vector<uint64_t>& p5_64,
    const std::vector<uint16_t>& rem_b,
    const std::vector<uint32_t>& a_min_tbl,
    const std::vector<uint32_t>& a_max_tbl,
    const std::vector<uint32_t>& ga_data,
    const std::vector<uint32_t>& ga_off)
{
    std::vector<std::pair<uint32_t, uint32_t>> matches;
    for (uint32_t idx = 0; idx < num_b; ++idx) {
        uint32_t lo = a_min_tbl[idx];
        uint32_t hi = a_max_tbl[idx];
        if (lo > hi) continue;

        uint32_t v = rem_b[idx];
        uint32_t u = (r >= v) ? (r - v) : (r + M - v);
        auto it_lo = std::lower_bound(ga_data.begin() + ga_off[u], ga_data.begin() + ga_off[u + 1], lo);
        auto it_hi = std::upper_bound(it_lo, ga_data.begin() + ga_off[u + 1], hi);

        uint32_t b = b_min + idx;
        uint64_t pb = p5_64[b];
        for (auto it = it_lo; it != it_hi; ++it) {
            uint32_t a = *it;
            if (p5_64[a] + pb == target_hash) {
                matches.push_back({a, b});
            }
        }
    }

    for (size_t i = 0; i < matches.size(); ++i) {
        for (size_t j = i + 1; j < matches.size(); ++j) {
            uint32_t a = matches[i].first, b = matches[i].second;
            uint32_t c = matches[j].first, d = matches[j].second;
            if (!((a == c && b == d) || (a == d && b == c))) {
                u128 lhs = add128(pow5_exact(a), pow5_exact(b));
                u128 rhs = add128(pow5_exact(c), pow5_exact(d));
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

void run_band_gpu(double S_MIN, double S_MAX, uint32_t M) {
    uint32_t b_min = (uint32_t)std::max(1.0, std::floor(std::pow(S_MIN / 2.0, 0.2)) - 10.0);
    uint32_t b_max = (uint32_t)(std::ceil(std::pow(S_MAX, 0.2)) + 10.0);
    uint32_t num_b = b_max - b_min + 1;

    std::cout << "------------------------------------------------------------\n";
    std::cout << "Band: " << std::scientific << std::setprecision(4)
              << S_MIN << " to " << S_MAX << std::fixed << "\n";
    std::cout << "b in [" << b_min << ", " << b_max << "] (" << num_b
              << " values) | M = " << M << " prime buckets\n";

    std::vector<uint64_t> h_p5_64(b_max + 1);
    std::vector<uint16_t> h_rem_b(num_b);
    std::vector<std::vector<uint32_t>> groups_a(M);

    for (uint32_t i = 1; i <= b_max; ++i) {
        uint64_t x = i;
        h_p5_64[i] = x * x * x * x * x;

        uint64_t xm = x % M;
        uint64_t x2 = (xm * xm) % M;
        uint64_t x4 = (x2 * x2) % M;
        uint16_t rem = (uint16_t)((x4 * xm) % M);

        groups_a[rem].push_back(i);
        if (i >= b_min) {
            h_rem_b[i - b_min] = rem;
        }
    }

    std::vector<uint32_t> h_ga_off(M + 1, 0);
    std::vector<uint32_t> h_ga_data;
    h_ga_data.reserve(b_max);
    for (uint32_t u = 0; u < M; ++u) {
        h_ga_off[u] = (uint32_t)h_ga_data.size();
        h_ga_data.insert(h_ga_data.end(), groups_a[u].begin(), groups_a[u].end());
    }
    h_ga_off[M] = (uint32_t)h_ga_data.size();

    std::vector<uint32_t> h_a_min(num_b), h_a_max(num_b);
    uint64_t est_pairs = 0;
    for (uint32_t b = b_min; b <= b_max; ++b) {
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

    uint32_t max_bucket_pairs = (uint32_t)((est_pairs / M) * 1.15 + 1000000);
    std::cout << "Est. pairs: ~" << std::setprecision(2) << (est_pairs / 1e9)
              << "B | Max bucket alloc: " << (max_bucket_pairs / 1e6) << "M keys\n";

    uint64_t *d_p5_64, *d_keys_in, *d_keys_out, *d_dup_hashes;
    uint16_t *d_rem_b;
    uint32_t *d_ga_data, *d_ga_off, *d_a_min, *d_a_max;
    uint32_t *d_start_idx, *d_counts, *d_offsets, *d_dup_count;

    const uint32_t MAX_DUPS = 1024;
    CUDA_CHECK(cudaMalloc(&d_p5_64, (b_max + 1) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_rem_b, num_b * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_ga_data, h_ga_data.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ga_off, (M + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_a_min, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_a_max, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_start_idx, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_counts, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_offsets, num_b * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_keys_in, max_bucket_pairs * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_keys_out, max_bucket_pairs * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_dup_hashes, MAX_DUPS * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_dup_count, sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_p5_64, h_p5_64.data(), (b_max + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rem_b, h_rem_b.data(), num_b * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga_data, h_ga_data.data(), h_ga_data.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga_off, h_ga_off.data(), (M + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_min, h_a_min.data(), num_b * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_max, h_a_max.data(), num_b * sizeof(uint32_t), cudaMemcpyHostToDevice));

    size_t scan_temp_bytes = 0, sort_temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, scan_temp_bytes, d_counts, d_offsets, num_b);
    cub::DeviceRadixSort::SortKeys(nullptr, sort_temp_bytes, d_keys_in, d_keys_out, max_bucket_pairs);
    size_t temp_bytes = std::max(scan_temp_bytes, sort_temp_bytes);
    void* d_temp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total_checked = 0;
    uint64_t band_checksum = 0;
    uint32_t total_hash_dups = 0;

    int threads = 256;
    int blocks_b = (num_b + threads - 1) / threads;

    for (uint32_t r = 0; r < M; ++r) {
        count_pairs_kernel<<<blocks_b, threads>>>(
            r, M, b_min, num_b, d_rem_b, d_a_min, d_a_max, d_ga_data, d_ga_off, d_start_idx, d_counts);

        cub::DeviceScan::ExclusiveSum(d_temp, scan_temp_bytes, d_counts, d_offsets, num_b);

        uint32_t last_off = 0, last_cnt = 0;
        CUDA_CHECK(cudaMemcpy(&last_off, d_offsets + num_b - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&last_cnt, d_counts + num_b - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t num_pairs = last_off + last_cnt;

        if (num_pairs == 0) continue;
        if (num_pairs > max_bucket_pairs) {
            std::cerr << "Bucket overflow! Increase max_bucket_pairs.\n";
            exit(1);
        }

        generate_sums_kernel<<<blocks_b, threads>>>(
            b_min, num_b, d_p5_64, d_ga_data, d_start_idx, d_counts, d_offsets, d_keys_in);

        cub::DeviceRadixSort::SortKeys(d_temp, sort_temp_bytes, d_keys_in, d_keys_out, num_pairs);

        CUDA_CHECK(cudaMemset(d_dup_count, 0, sizeof(uint32_t)));
        int blocks_p = (num_pairs + threads - 1) / threads;
        find_duplicates_kernel<<<blocks_p, threads>>>(num_pairs, d_keys_out, d_dup_hashes, d_dup_count, MAX_DUPS);

        uint32_t h_dup_count = 0;
        CUDA_CHECK(cudaMemcpy(&h_dup_count, d_dup_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        uint64_t k_first = 0, k_last = 0;
        CUDA_CHECK(cudaMemcpy(&k_first, d_keys_out, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&k_last, d_keys_out + num_pairs - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        band_checksum ^= (k_first ^ (k_last * 0x9e3779b97f4a7c15ULL));

        if (h_dup_count > 0) {
            total_hash_dups += h_dup_count;
            uint32_t n_copy = std::min(h_dup_count, MAX_DUPS);
            std::vector<uint64_t> h_dups(n_copy);
            CUDA_CHECK(cudaMemcpy(h_dups.data(), d_dup_hashes, n_copy * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (uint64_t h : h_dups) {
                verify_collision_on_host(h, r, M, b_min, num_b, h_p5_64, h_rem_b, h_a_min, h_a_max, h_ga_data, h_ga_off);
            }
        }

        total_checked += num_pairs;

        if ((r + 1) % 50 == 0 || (r + 1) == M) {
            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - t0).count();
            double rate = total_checked / std::max(dt, 1e-6);
            double pct = 100.0 * (r + 1) / M;
            std::cout << std::fixed << std::setprecision(1)
                      << "  ..." << std::setw(5) << pct << "% (" << (r + 1) << "/" << M
                      << ") | " << (total_checked / 1e9) << "B pairs | "
                      << (rate / 1e9) << "B/sec | " << dt << "s\n";
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Band DONE! " << total_checked << " pairs in "
              << std::fixed << std::setprecision(2) << dt << "s ("
              << (total_checked / dt / 1e9) << "B pairs/sec) | 64-bit hash dups: "
              << total_hash_dups << " | chk=0x" << std::hex << band_checksum << std::dec << "\n";

    std::ofstream log("lps_cuda_progress.log", std::ios::app);
    log << "DONE [" << std::scientific << std::setprecision(4) << S_MIN << ", " << S_MAX
        << "] | pairs=" << total_checked << " | time=" << std::fixed << std::setprecision(2)
        << dt << "s (" << (total_checked / dt / 1e9) << "B/s) | chk=0x"
        << std::hex << band_checksum << std::dec << "\n";

    cudaFree(d_temp); cudaFree(d_p5_64); cudaFree(d_rem_b);
    cudaFree(d_ga_data); cudaFree(d_ga_off); cudaFree(d_a_min); cudaFree(d_a_max);
    cudaFree(d_start_idx); cudaFree(d_counts); cudaFree(d_offsets);
    cudaFree(d_keys_in); cudaFree(d_keys_out); cudaFree(d_dup_hashes); cudaFree(d_dup_count);
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "=== CUDA LPS FRONTIER HUNTER (Keys-Only Radix Sort) ===\n";
    std::cout << "GPU: " << prop.name << " (" << (prop.totalGlobalMem / (1024 * 1024)) << " MB VRAM)\n\n";

    // Resumes cleanly after [1.3582e+36, 1.3592e+36]
    double current_start = 1.3592e36;
    const double step_size = 0.0010e36;
    const uint32_t M = 613; // Prime in the 600s where 5 does not divide M-1

    while (true) {
        double next_end = current_start + step_size;
        run_band_gpu(current_start, next_end, M);
        current_start = next_end;
    }
    return 0;
}