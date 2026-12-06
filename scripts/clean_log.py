import re
import sys
from pathlib import Path

IN_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("lps_cuda_progress.log")
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("lps_cuda_progress_clean.log")

# Tag to append to early GTX 1650 lines that have no version tag
LEGACY_TAG = "v1 (GTX 1650)"

LINE_RE = re.compile(
    r"DONE \[\s*([0-9.eE+-]+),\s*([0-9.eE+-]+)\s*\]"
)
VER_RE = re.compile(r"\|\s*v\d+")

def main():
    if not IN_PATH.exists():
        print(f"Log not found: {IN_PATH}")
        return

    entries = []
    tagged_count = 0

    for line in IN_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        m = LINE_RE.search(line)
        if not m:
            continue
        lo, hi = float(m.group(1)), float(m.group(2))
        has_ver = bool(VER_RE.search(line))
        if not has_ver:
            line = f"{line} | {LEGACY_TAG}"
            tagged_count += 1
        entries.append((lo, hi, has_ver, line))

    # Sort by start bound, then end bound; if exact duplicate bounds exist, prefer newer versioned line
    entries.sort(key=lambda x: (x[0], x[1], x[2]))

    deduped = []
    dups_removed = 0
    for lo, hi, has_ver, line in entries:
        if deduped and deduped[-1][0] == lo and deduped[-1][1] == hi:
            deduped[-1] = (lo, hi, has_ver, line)  # keep later/newer version
            dups_removed += 1
        else:
            deduped.append((lo, hi, has_ver, line))

    OUT_PATH.write_text("\n".join(x[3] for x in deduped) + "\n")

    print(f"Read bands        : {len(entries)}")
    print(f"Tagged GTX 1650   : {tagged_count} lines (added '| {LEGACY_TAG}')")
    print(f"Exact dups dropped: {dups_removed}")
    print(f"Written to        : {OUT_PATH} ({len(deduped)} bands, sorted)")

if __name__ == "__main__":
    main()