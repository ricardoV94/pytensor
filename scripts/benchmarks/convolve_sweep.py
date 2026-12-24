"""Interleave hot Convolve1d calls across revisions and alternative valid cutoffs."""

# ruff: noqa: T201
import argparse
import csv
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import psutil


def worker(source, variant):
    import gc

    import numpy as np
    from convolve1d import cases, inputs, verify

    import pytensor
    import pytensor.tensor as pt
    from pytensor.tensor.signal import convolve1d

    assert Path(pytensor.__file__).resolve().is_relative_to(source)
    benchmarks = {}
    if variant in ("base", "head"):
        for name, build, points, check in cases(1):
            fn = build()
            for layout, args in points.items():
                check(fn(*args), args)
                benchmarks[f"pr/{name}/{layout}"] = (fn, args, 120)
    for dtype in ("float32", "float64"):
        x = pt.matrix("signal", shape=(8, None), dtype=dtype)
        w = pt.matrix("kernel", shape=(8, None), dtype=dtype)
        y = convolve1d(x, w, mode="valid")
        loss = (y**2).sum()
        for task, output in [("fit", [loss, pt.grad(loss, w)]), ("forward", y)]:
            fn = pytensor.function([x, w], output, trust_input=True, mode="NUMBA")
            # m counts outputs. If m <= k and k >= 16, the second guard
            # already selects a reduction, irrespective of the first guard.
            shapes = [(64, 64), (65, 64), (104, 96)]
            shapes += [
                (m, k) for m in (256, 2048) for k in (32, 48, 63, 64, 65, 96, 128, 192)
            ]
            # Add lengths with less regular vector tails.
            shapes += [
                (m, k)
                for m in (156, 513)
                for k in (48, 63, 64, 65, 87, 96, 127, 128, 129)
            ]
            for m, k in shapes:
                calls = max(3, min(100, 500_000 // (m * k)))
                for layout, args in inputs(dtype, "valid", m, k).items():
                    result = fn(*args)
                    if task == "fit":
                        verify(result, args, "valid")
                    else:
                        ref = np.stack(
                            [
                                np.convolve(
                                    a.astype(np.float64), b.astype(np.float64), "valid"
                                )
                                for a, b in zip(*args, strict=True)
                            ]
                        )
                        np.testing.assert_allclose(
                            result,
                            ref,
                            rtol=1e-4 if dtype == "float32" else 1e-10,
                            atol=1e-4 if dtype == "float32" else 1e-10,
                        )
                    key = f"sweep/{dtype}/{task}/{layout}/{m}/{k}"
                    benchmarks[key] = (fn, args, calls)
    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):
        process.cpu_affinity(process.cpu_affinity()[:1])
    gc.collect()
    gc.disable()
    print(json.dumps({key: value[2] for key, value in benchmarks.items()}), flush=True)
    for line in sys.stdin:
        fn, data, calls = benchmarks[line.strip()]
        for _ in range(3):
            fn(*data)
        start = time.perf_counter_ns()
        for _ in range(calls):
            fn(*data)
        print((time.perf_counter_ns() - start) / calls / 1000, flush=True)


def clone_variant(head, dest, variant):
    """Change only the long-filter cutoff in a disposable copy of head."""
    shutil.copytree(
        head / "pytensor",
        dest / "pytensor",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    dispatch = dest / "pytensor/link/numba/dispatch/signal/conv.py"
    source = dispatch.read_text(encoding="utf-8")
    guard = "k >= 64 or "
    assert source.count(guard) == 1
    replacement = "" if variant == "off" else f"k >= {int(variant)} or "
    dispatch.write_text(source.replace(guard, replacement), encoding="utf-8")
    return dest


def compare(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        tmp = Path(temp)
        sources = {"base": args.base.resolve(), "head": args.head.resolve()}
        for name in ("32", "128", "off"):
            sources[name] = clone_variant(sources["head"], tmp / name, name)
        children = {}
        # Separate processes keep the dispatch registry and compiler caches isolated.
        for name in rng.sample(list(sources), len(sources)):
            source = sources[name]
            cache = tmp / f"cache-{name}"
            p = shlex.quote((cache / "pt").as_posix())
            c = shlex.quote((cache / "pt" / "c").as_posix())
            env = dict(
                os.environ,
                PYTHONPATH=str(source),
                PYTENSOR_FLAGS=f"cxx=,blas__ldflags=,base_compiledir={p},compiledir={c},numba__cache=True",
                NUMBA_CACHE_DIR=str(cache / "nb"),
                NUMBA_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONHASHSEED="0",
                PYTHONUTF8="1",
            )
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", name]
            children[name] = stack.enter_context(
                subprocess.Popen(
                    cmd,
                    cwd=source,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
        groups = {}
        calls = {}
        for name, child in children.items():
            ready = child.stdout.readline()
            if not ready:
                raise RuntimeError(f"worker {name} failed during setup")
            cases = json.loads(ready)
            for key, count in cases.items():
                assert calls.setdefault(key, count) == count
                groups.setdefault(key, []).append(name)
            print(name, "verified", len(cases), "cases", flush=True)
        assert len(groups) == 308
        for key, names in groups.items():
            assert set(names) == (
                {"base", "head"}
                if key.startswith("pr/")
                else {"base", "32", "head", "128", "off"}
            )
        timings = {}
        with (out / f"{args.tag}.csv").open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["round", "case", "variant", "calls", "us"])
            for i in range(args.rounds):
                for key in rng.sample(list(groups), len(groups)):
                    for name in rng.sample(groups[key], len(groups[key])):
                        child = children[name]
                        print(key, file=child.stdin, flush=True)
                        us = float(child.stdout.readline())
                        w.writerow([i, key, name, calls[key], us])
                        timings.setdefault((key, name), []).append(us)
                stream.flush()
        for child in children.values():
            child.stdin.close()
        for child in children.values():
            if child.wait():
                raise RuntimeError("benchmark subprocess failed")
    with (out / f"{args.tag}-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "case",
                "alternative",
                "alternative_us",
                "head_us",
                "head_speedup",
                "head_wins",
            ]
        )
        for key, names in sorted(groups.items()):
            for name in sorted(set(names) - {"head"}):
                alt = timings[key, name]
                head = timings[key, "head"]
                ratios = [a / h for a, h in zip(alt, head, strict=True)]
                w.writerow(
                    [
                        key,
                        name,
                        statistics.median(alt),
                        statistics.median(head),
                        statistics.median(ratios),
                        sum(r > 1 for r in ratios),
                    ]
                )
    print("Completed", args.tag, len(groups), "cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results"))
    parser.add_argument("--rounds", type=int, default=17)
    parser.add_argument("--tag", default="sweep")
    parser.add_argument("--seed", type=int, default=831)
    parser.add_argument("--worker")
    options = parser.parse_args()
    if options.worker:
        worker(Path.cwd().resolve(), options.worker)
    else:
        compare(options)
