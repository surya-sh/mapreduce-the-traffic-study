"""Differential test of the verified deployment job (`driver/src/bin/route_job.rs`).

For random deployments it checks, route by route:

1. Bit for bit: the Rust job, run as MapReduce would run it (trips shuffled and split into
   random map tasks, the map output split into random combiner tasks, everything sorted and
   reduced, then finalized), equals an exact integer reference written from `Spec.V2`
   (clip to [0, 240] minutes, sum, floor-divide, clamp to the box, free flow when no trips).
2. Against the study's own float pipeline (`jobs.route_times.RouteTimes` and
   `Problem.estimate`): where no trip is outside [0, 240] minutes, the Rust estimate is never
   above the float estimate and less than 1/1000 minute below it.
3. Invalid inputs are rejected with a non-zero exit: more than 3 decimals, garbage, a box out
   of range, more trips than --max-trips, a partial that cannot come from valid trips.

    python3 tests/route_job_check.py [cases]
"""

import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jobs  # noqa: E402
from jobs.route_times import RouteTimes  # noqa: E402

BIN = ROOT / "driver" / "target" / "release" / "route_job"
SCALE, BOUND = 1000, 240 * 1000


def run(mode: str, text: str, *args: str, ok: bool = True) -> str:
    p = subprocess.run([str(BIN), mode, *args], input=text, capture_output=True, text=True)
    if ok and p.returncode != 0:
        raise AssertionError(f"route_job {mode} failed: {p.stderr}")
    if not ok and p.returncode == 0:
        raise AssertionError(f"route_job {mode} accepted invalid input:\n{text[:200]}")
    return p.stdout


def sort_lines(lines: list[str]) -> str:
    # Hadoop's shuffle sorts by key as text; equal keys end up adjacent, which is all the
    # reducer needs.
    return "".join(sorted(lines, key=lambda line: line.split("\t", 1)[0]))


def splits(items: list[str], rng: random.Random) -> list[list[str]]:
    k = rng.randint(1, 6)
    cuts = sorted(rng.randint(0, len(items)) for _ in range(k - 1))
    bounds = [0, *cuts, len(items)]
    return [items[a:b] for a, b in zip(bounds, bounds[1:])]


def text_of(milli: int, rng: random.Random) -> str:
    """Minutes as the study writes them (3 decimals), or a shorter exact form."""
    sign = "-" if milli < 0 else ""
    a, b = divmod(abs(milli), SCALE)
    style = rng.random()
    if b == 0 and style < 0.3:
        return f"{sign}{a}"
    if b % 100 == 0 and style < 0.5:
        return f"{sign}{a}.{b // 100}"
    if b % 10 == 0 and style < 0.7:
        return f"{sign}{a}.{b // 10:02d}"
    return f"{sign}{a}.{b:03d}"


def mapreduce(trips: list[str], box: str, rng: random.Random) -> dict[int, tuple[int, int]]:
    rng.shuffle(trips)
    mapped: list[str] = []
    for task in splits(trips, rng):
        mapped += run("map", "".join(task)).splitlines(keepends=True)
    rng.shuffle(mapped)
    combined: list[str] = []
    for task in splits(mapped, rng):
        combined += run("combine", sort_lines(task)).splitlines(keepends=True)
    reduced = run("reduce", sort_lines(combined))
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
        f.write(box)
    out = run("finalize", reduced, "--box", f.name)
    Path(f.name).unlink()
    rows = {}
    for line in out.splitlines():
        r, n, est = line.split("\t")
        rows[int(r)] = (int(n), int(est))
    return rows


def reference(milli: list[int], lo: int, hi: int) -> int:
    if not milli:
        return lo
    total = sum(min(BOUND, max(0, m)) for m in milli)
    return min(hi, max(lo, total // len(milli)))


def one_case(rng: random.Random, workdir: Path, case: int) -> float:
    d = rng.randint(1, 60)
    lo = [rng.randint(500, 10_000) for _ in range(d)]
    hi = [x * rng.choice([2, 4, 8]) for x in lo]
    hi = [min(h, BOUND) for h in hi]
    outliers = rng.random() < 0.3
    by_route: dict[int, list[int]] = {}
    trips: list[str] = []
    for r in range(d):
        n = 0 if rng.random() < 0.15 else rng.randint(1, 300)
        ms = [
            min(BOUND, max(1, int(rng.lognormvariate(0, 0.4) * rng.uniform(lo[r], hi[r]))))
            for _ in range(n)
        ]
        if outliers and ms:
            ms[0] = rng.choice([-rng.randint(1, 10**6), BOUND + rng.randint(1, 10**7)])
        by_route[r] = ms
        trips += [f"{r}\t{text_of(m, rng)}\n" for m in ms]
    box = "".join(f"{r}\t{lo[r]}\t{hi[r]}\n" for r in range(d))
    got = mapreduce(trips, box, rng)

    # 1. Bit for bit against the exact reference.
    assert set(got) == set(range(d)), f"case {case}: routes {sorted(got)} != 0..{d - 1}"
    for r in range(d):
        want = reference(by_route[r], lo[r], hi[r])
        assert got[r] == (len(by_route[r]), want), f"case {case} route {r}: {got[r]} != {want}"

    # 2. Against the study's float job, where no trip needs clipping.
    worst = 0.0
    if not outliers:
        path = workdir / f"trips_{case}.tsv"
        path.write_text("".join(f"{r}\t{m / SCALE:.3f}\n" for r, ms in by_route.items() for m in ms))
        rows = jobs.run(RouteTimes, [str(path)], "inline").rows
        for r in range(d):
            if r in rows:
                mean = rows[r][1]
                est = min(hi[r] / SCALE, max(lo[r] / SCALE, mean))
            else:
                est = lo[r] / SCALE
            gap = est - got[r][1] / SCALE
            assert -1e-9 <= gap < 1 / SCALE + 1e-9, f"case {case} route {r}: float {est}, rust {got[r][1]}"
            worst = max(worst, gap * SCALE)
    return worst


def rejects() -> int:
    bad_box = "0\t5000\t4000\n"
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
        f.write(bad_box)
    cases = [
        ("map", "0\t1.2345\n", ()),  # four decimals
        ("map", "0\tabc\n", ()),
        ("map", "0\t--5\n", ()),
        ("map", "x\t5.0\n", ()),
        ("reduce", "0\t2\t-1\n", ()),  # negative total
        ("reduce", "0\t1\t240001\n", ()),  # total above count * bound
        ("reduce", "0\t2\t10\n0\t2\t10\n", ("--max-trips", "3")),  # counts add past max
        ("finalize", "0\t1\t5000\n", ("--box", f.name)),  # lo > hi
        ("map", "0\t1.0\n", ("--scale", "1024")),  # not a power of ten
    ]
    for mode, text, args in cases:
        run(mode, text, *args, ok=False)
    Path(f.name).unlink()
    return len(cases)


def main() -> None:
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = random.Random(20261128)
    with tempfile.TemporaryDirectory() as tmp:
        worst = max(one_case(rng, Path(tmp), c) for c in range(cases))
    n = rejects()
    print(
        f"PASS: {n} invalid inputs rejected; {cases} random deployments through route_job "
        f"(map/combine/reduce/finalize on random splits) matched the Spec.V2 reference bit for bit; "
        f"largest gap below the study's float RouteTimes estimate = {worst:.3f} of 1/{SCALE} minute"
    )


if __name__ == "__main__":
    main()
