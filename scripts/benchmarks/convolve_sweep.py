"""Interleaved Convolve1d comparisons on the PR grid and targeted controls."""

# ruff: noqa: T201
import argparse
import csv
import gc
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


# Every control starts from the same head and changes one decision.
SUITES = {
    "grid": ("base", "head"),
    "groups": ("head", "single", "group4", "group16"),
    "cutoff": ("head", "cut32", "cut128", "off"),
    "few": ("head", "few_off", "few8", "few_wide"),
    "fixed": ("head", "toggle_fixed"),
}


def graphs(suite):
    if suite == "grid":
        # Same 296 layout/task combinations as the local report.
        for mode in ("valid", "full"):
            yield (
                "64",
                "dyn",
                mode,
                [
                    (31, 16),
                    (183, 6),
                    (167, 12),
                    (3661, 12),
                    (167, 33),
                    (3661, 33),
                    (3661, 39),
                    (3661, 48),
                    (3661, 63),
                    (167, 64),
                    (167, 156),
                    (256, 256),
                    (2048, 128),
                    (8192, 8),
                ],
            )
            for n, k in [
                (31, 16),
                (183, 6),
                (167, 12),
                (3661, 12),
                (3661, 33),
                (167, 156),
            ]:
                yield "64", "static", mode, [(n, k)]
            for k in (12, 33):
                yield "64", "filter", mode, [(167, k), (3661, k)]
            yield (
                "32",
                "dyn",
                mode,
                [(167, 12), (3661, 12), (3661, 33), (3661, 63), (167, 64), (167, 156)],
            )
            yield "32", "static", mode, [(3661, 12)]
        for precision, taps in [("64", (39, 48, 63)), ("32", (12, 48, 63))]:
            for k in taps:
                yield precision, "filter", "valid", [(167, k), (3661, k)]
        return

    for precision in ("64", "32"):
        if suite == "fixed":
            for k in (8, 12, 16, 24, 31, 32, 33, 39, 48, 63):
                yield precision, "filter", "valid", [(167, k), (3661, k)]
        elif suite == "groups":
            taps = (6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 39, 48, 55, 63)
            yield precision, "dyn", "valid", [(n, k) for k in taps for n in (167, 3661)]
        elif suite == "cutoff":
            # Hold the number of valid outputs m fixed across filter lengths.
            taps = (31, 32, 33, 48, 55, 63, 64, 65, 87, 96, 127, 128, 129, 192)
            yield (
                precision,
                "dyn",
                "valid",
                [(m + k - 1, k) for k in taps for m in (156, 256, 513, 2048) if m > k],
            )
        elif suite == "few":
            yield (
                precision,
                "dyn",
                "valid",
                [
                    (m + k - 1, k)
                    for k in (8, 15, 16, 17, 31, 32, 33)
                    for m in (k - 1, k, k + 1, 2 * k)
                ],
            )


def worker(source, suite, reverse):
    import numpy as np

    import pytensor
    import pytensor.tensor as pt
    from pytensor.tensor.signal import convolve1d

    assert Path(pytensor.__file__).resolve().is_relative_to(source)
    benchmarks = {}
    specs = list(graphs(suite))
    if reverse:
        specs.reverse()
    for precision, known, mode, shapes in specs:
        dtype = "float" + precision
        n0, k0 = shapes[0]
        x = pt.matrix(
            "signal", shape=(8, n0 if known == "static" else None), dtype=dtype
        )
        w = pt.matrix("kernel", shape=(8, None if known == "dyn" else k0), dtype=dtype)
        y = convolve1d(x, w, mode=mode)
        loss = (y**2).sum()
        for task, output in [("fwd", y), ("fit", [loss, pt.grad(loss, w)])]:
            fn = pytensor.function([x, w], output, trust_input=True, mode="NUMBA")
            for n, k in shapes:
                rng = np.random.default_rng([119, mode == "full"])
                signal = rng.normal(size=(8, n)).astype(dtype)
                if (n, k) == (167, 12):
                    signal[:, :11] = 0
                weights = rng.normal(size=(8, k)).astype(dtype)
                ref = np.stack(
                    [
                        np.convolve(a.astype(float), b.astype(float), mode)
                        for a, b in zip(signal, weights, strict=True)
                    ]
                )
                tol = 1e-4 if precision == "32" else 1e-9
                if task == "fit":
                    grad = np.stack(
                        [
                            np.convolve(a[::-1].astype(float), 2 * z, "valid")
                            for a, z in zip(signal, ref, strict=True)
                        ]
                    )
                    rms = np.sqrt(np.mean(grad**2, axis=1, keepdims=True))
                for layout in ("C", "F"):
                    data = (np.array(signal, order=layout), weights)
                    result = fn(*data)
                    if task == "fit":
                        np.testing.assert_allclose(result[0], (ref**2).sum(), rtol=tol)
                        np.testing.assert_allclose(
                            result[1] / rms, grad / rms, rtol=tol, atol=tol
                        )
                    else:
                        np.testing.assert_allclose(result, ref, rtol=tol, atol=tol)
                    key = f"{precision}_{known}_{mode}_{n}_{k}_{layout}_{task}"
                    assert key not in benchmarks
                    benchmarks[key] = (fn, data)
    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):
        process.cpu_affinity(process.cpu_affinity()[:1])
    gc.collect()
    gc.disable()
    print(json.dumps(sorted(benchmarks)), flush=True)
    for line in sys.stdin:
        key, count = line.split()
        fn, data = benchmarks[key]
        calls = int(count)
        fn(*data)
        start = time.perf_counter_ns()
        for _ in range(calls):
            fn(*data)
        print((time.perf_counter_ns() - start) / calls / 1000, flush=True)


def clone_variant(head, dest, variant):
    """Use private source and compiler caches for every alternative."""
    shutil.copytree(
        head / "pytensor",
        dest / "pytensor",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    dispatch = dest / "pytensor/link/numba/dispatch/signal/conv.py"
    source = dispatch.read_text(encoding="utf-8")
    if variant in ("single", "group4", "group16"):
        lo = source.index("                stop = k - k % 8")
        hi = source.index("        return out\n", lo)
        if variant == "single":
            block = """                for i in range(length):
                    out[i] = signal[i] * y[k - 1]
                for j in range(1, k):
                    window = signal[j : j + length]
                    weight = y[k - 1 - j]
                    for i in range(length):
                        out[i] += window[i] * weight
"""
        else:
            block = source[lo:hi]
            assert block.count("8") == 5
            block = block.replace("8", variant.removeprefix("group"))
        source = source[:lo] + block + source[hi:]
    else:
        changes = {
            "cut32": ("k >= 64 or ", "k >= 32 or "),
            "cut128": ("k >= 64 or ", "k >= 128 or "),
            "off": ("k >= 64 or ", ""),
            "few_off": ("k >= 16 and length <= k", "False"),
            "few8": ("k >= 16 and length <= k", "k >= 8 and length <= k"),
            "few_wide": ("k >= 16 and length <= k", "k >= 16 and length <= 2 * k"),
            # Same known filters as head. Disable exact loops up through 32
            # and enable them for 33-63. The gradient has dynamic lengths.
            "toggle_fixed": ("2 <= static_k <= 32", "33 <= static_k <= 63"),
        }
        old, new = changes[variant]
        assert source.count(old) == 1
        source = source.replace(old, new)
    compile(source, str(dispatch), "exec")
    dispatch.write_text(source, encoding="utf-8")
    return dest


def sample(child, key, calls):
    print(key, calls, file=child.stdin, flush=True)
    return float(child.stdout.readline())


def compare(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    suite = args.suite
    tag = f"{suite}-{args.tag}"
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        tmp = Path(temp)
        sources = {"base": args.base.resolve(), "head": args.head.resolve()}
        for name in SUITES[suite]:
            if name not in sources:
                sources[name] = clone_variant(sources["head"], tmp / name, name)
        children = {}
        for name in rng.sample(SUITES[suite], len(SUITES[suite])):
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
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--suite",
                suite,
                "--tag",
                args.tag,
            ]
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
        keys = None
        for name, child in children.items():
            ready = child.stdout.readline()
            if not ready:
                raise RuntimeError(f"worker {name} failed during setup")
            cases = json.loads(ready)
            if keys is None:
                keys = cases
            assert keys == cases
            print(tag, name, "verified", len(cases), "cases", flush=True)
        assert (
            len(keys)
            == {"grid": 296, "groups": 256, "fixed": 160, "cutoff": 440, "few": 224}[
                suite
            ]
        )
        calls = {}
        for key in keys:
            times = [sample(child, key, 3) for child in children.values()]
            calls[key] = max(1, min(250, int(420 / statistics.median(times))))
        timings = {}
        with (out / f"{tag}.csv").open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["round", "case", "variant", "calls", "us"])
            for i in range(args.rounds):
                for key in rng.sample(keys, len(keys)):
                    for name in rng.sample(list(children), len(children)):
                        us = sample(children[name], key, calls[key])
                        w.writerow([i, key, name, calls[key], us])
                        timings.setdefault((key, name), []).append(us)
                stream.flush()
        for child in children.values():
            child.stdin.close()
        for child in children.values():
            if child.wait():
                raise RuntimeError("benchmark subprocess failed")
    with (out / f"{tag}-summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["case", "alternative", "alternative_us", "head_us", "head_speedup"])
        for key in keys:
            for name in sorted(set(children) - {"head"}):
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
                    ]
                )
    print("Completed", tag, len(keys), "cases", flush=True)


def changed(suite, key, alternative):
    """Report changed forward schedules separately from same-path controls."""
    _, _, _, n, k, _, _ = key.split("_")
    k = int(k)
    m = int(n) - k + 1
    if suite == "groups":
        return (
            k >= min(8, int(alternative[5:]))
            if alternative.startswith("group")
            else True
        )
    if suite == "cutoff":
        stop = {"cut32": 32, "cut128": 128, "off": float("inf")}[alternative]
        return (k >= 64) != (k >= stop)
    if suite == "few":
        other = {
            "few_off": False,
            "few8": k >= 8 and m <= k,
            "few_wide": k >= 16 and m <= 2 * k,
        }
        return (k >= 16 and m <= k) != other[alternative]
    return True


def summarize(args):
    import platform

    suite = args.suite
    out = args.output

    def load(tag):
        with (out / f"{suite}-{tag}-summary.csv").open(newline="") as stream:
            return {
                (r["case"], r["alternative"]): float(r["head_speedup"])
                for r in csv.DictReader(stream)
            }

    a, b = load("1"), load("2")
    assert a.keys() == b.keys()
    label = {
        "grid": "Main vs PR",
        "groups": "Group width vs 8",
        "cutoff": "Long cutoff vs 64",
        "few": "Few outputs rule",
        "fixed": "Fixed bound on vs off",
    }[suite]
    lines = [
        f"### {label} · {platform.machine()}",
        "Speedup = alternative time / PR time. A win requires >1.05x in both builds. A loss requires <0.95x in both.",
        "Raw CSVs include unchanged forward paths. The policy tables count changed forward paths only.",
        "",
        "| Alternative | Cases | PR wins | PR losses | Other |",
        "|---|---:|---:|---:|---:|",
    ]
    groups = {}
    losses = []
    with (out / f"{suite}-paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["case", "alternative", "included", "speedup1", "speedup2", "result"]
        )
        for key, alt in sorted(a):
            first, second = a[key, alt], b[key, alt]
            included = changed(suite, key, alt)
            result = (
                "win"
                if min(first, second) > 1.05
                else "loss"
                if max(first, second) < 0.95
                else "other"
            )
            writer.writerow([key, alt, included, first, second, result])
            if not included:
                continue
            dtype, known, _, _, k, _, task = key.split("_")
            if suite == "grid":
                labels = ["main", f"main · {task}"]
                if known == "dyn":
                    labels.append("main · dynamic")
            else:
                if suite == "fixed":
                    alt = "no fixed loop" if int(k) <= 32 else "extend fixed to 63"
                labels = [f"{alt} · float{dtype} · {task}"]
            for name in labels:
                groups.setdefault(name, []).append(result)
            if result == "loss":
                losses.append((max(first, second), key, alt, first, second))
    for name, values in sorted(groups.items()):
        lines.append(
            f"| {name} | {len(values)} | {values.count('win')} | {values.count('loss')} | {values.count('other')} |"
        )
    if losses:
        lines.extend(["", "Largest repeat losses, with both paired speedups", ""])
        for _, key, alt, x, y in sorted(losses)[:12]:
            lines.append(f"- `{key}` vs {alt} — {x:.3f}x and {y:.3f}x")
    text = "\n".join(lines) + "\n\n"
    print(text)
    (out / f"{suite}.md").write_text(text, encoding="utf-8")
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("revisions/base"))
    parser.add_argument("--head", type=Path, default=Path("revisions/head"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-results"))
    parser.add_argument("--rounds", type=int, default=17)
    parser.add_argument("--tag", default="1")
    parser.add_argument("--seed", type=int, default=12258)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    options = parser.parse_args()
    if options.worker:
        worker(Path.cwd().resolve(), options.suite, options.tag == "2")
    elif options.summarize:
        summarize(options)
    else:
        compare(options)
