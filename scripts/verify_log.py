import re
import sys
import math
from pathlib import Path

LOG_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("lps_cuda_progress.log")
TARGET_START = float(2**120)
TARGET_END = float(2**128)

LINE_RE = re.compile(
    r"DONE \[\s*([0-9.eE+-]+),\s*([0-9.eE+-]+)\s*\]\s*\|\s*pairs=(\d+)\s*\|\s*time=([0-9.]+)s.*?(v\d+(?:_\d+)?)?"
)

def main():
    if not LOG_PATH.exists():
        print(f"Log not found: {LOG_PATH}")
        return

    raw_intervals = []
    for lineno, line in enumerate(LOG_PATH.read_text().splitlines(), 1):
        m = LINE_RE.search(line)
        if not m:
            continue
        lo, hi = float(m.group(1)), float(m.group(2))
        pairs = int(m.group(3))
        secs = float(m.group(4))
        ver = m.group(5) or "unknown"
        raw_intervals.append((lo, hi, pairs, secs, ver, lineno))

    if not raw_intervals:
        print("No completed bands found in log.")
        return

    raw_intervals.sort(key=lambda x: (x[0], x[1]))

    merged = []
    gaps = []
    overlaps = 0
    total_pairs = 0
    total_secs = 0.0

    for lo, hi, pairs, secs, ver, lineno in raw_intervals:
        total_pairs += pairs
        total_secs += secs
        if not merged:
            merged.append([lo, hi])
            continue
        prev_lo, prev_hi = merged[-1]
        tol = max(1e30, prev_hi * 1e-4)  # tolerance for %.4e log rounding
        if lo > prev_hi + tol:
            gaps.append((prev_hi, lo))
            merged.append([lo, hi])
        else:
            if lo < prev_hi - tol:
                overlaps += 1
            merged[-1][1] = max(prev_hi, hi)

    cov_lo, cov_hi = merged[0][0], merged[-1][1]
    pct_2_128 = 100.0 * (cov_hi**0.4 - TARGET_START**0.4) / (TARGET_END**0.4 - TARGET_START**0.4)

    print("=== LPS PROGRESS LOG AUDIT ===")
    print(f"Parsed bands   : {len(raw_intervals)} (overlaps/re-runs: {overlaps})")
    print(f"Covered range  : {cov_lo:.6e} -> {cov_hi:.6e}")
    print(f"Target 2^120   : {TARGET_START:.6e} ({'COVERED' if cov_lo <= TARGET_START * 1.0001 else 'NOT STARTED AT 2^120'})")
    print(f"Target 2^128   : {TARGET_END:.6e} ({'REACHED!' if cov_hi >= TARGET_END * 0.9999 else f'{pct_2_128:.2f}% of pair work done'})")
    print(f"Total pairs    : {total_pairs:,} ({total_pairs / 1e12:.2f} trillion)")
    print(f"Total GPU time : {total_secs / 3600:.2f} hours (avg {total_pairs / max(total_secs, 1e-6) / 1e9:.2f} B/sec)")
    c_exact = 0.5 * (math.gamma(1.2) ** 2) / math.gamma(1.4)
    expected_pairs = c_exact * (cov_hi**0.4 - cov_lo**0.4)
    pct_over = 100.0 * (total_pairs - expected_pairs) / expected_pairs
    print(f"Expected (math): {expected_pairs:,.0f} ({expected_pairs / 1e12:.2f} trillion; logged is {pct_over:+.3f}% from ±10 padding/overlaps)")

    if gaps:
        print(f"\n[!] WARNING: {len(gaps)} GAP(S) DETECTED:")
        for g_lo, g_hi in gaps:
            print(f"    MISSING: [{g_lo:.6e}, {g_hi:.6e}]")
    else:
        print("\n[OK] ZERO GAPS DETECTED across covered range.")

if __name__ == "__main__":
    main()