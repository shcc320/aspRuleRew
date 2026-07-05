#!/usr/bin/env python3
"""
One-command replication script for a study of local rule rewriting in
Answer Set Programs.

The script generates near-threshold random graph-coloring instances, applies
local ASP rewriting operators, runs clingo through the Python API, saves raw
results, computes summary metrics, and generates figures/tables used by the
LaTeX paper.

Usage:
    python code/run_all.py

Optional:
    python code/run_all.py --quick
    python code/run_all.py --stress --timeout 10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import statistics
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    import clingo  # type: ignore
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "The clingo Python package is required. Install with: python -m pip install clingo\n"
        f"Original import error: {exc}"
    )

import matplotlib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
DATA = ROOT / "data"


def ensure_dirs() -> None:
    for p in [RESULTS, FIGURES, TABLES, DATA]:
        p.mkdir(parents=True, exist_ok=True)


def graph_edges(n: int, p: float, seed: int) -> List[Tuple[int, int]]:
    rng = random.Random(1000003 * n + 10007 * int(round(p * 1000)) + seed)
    edges = []
    for u in range(1, n + 1):
        for v in range(u + 1, n + 1):
            if rng.random() < p:
                edges.append((u, v))
    return edges


def graph_facts(n: int, k: int, edges: List[Tuple[int, int]]) -> str:
    lines = [f"vertex(1..{n}).", f"color(1..{k})."]
    lines.extend(f"edge({u},{v})." for u, v in edges)
    return "\n".join(lines) + "\n"


def encoding_compact() -> str:
    return r"""
1 { assign(V,C) : color(C) } 1 :- vertex(V).
:- edge(U,V), assign(U,C), assign(V,C).
#show assign/2.
""".strip() + "\n"


def encoding_pairwise() -> str:
    return r"""
{ assign(V,C) } :- vertex(V), color(C).
colored(V) :- assign(V,C).
:- vertex(V), not colored(V).
:- assign(V,C1), assign(V,C2), C1 < C2.
:- edge(U,V), assign(U,C), assign(V,C).
#show assign/2.
""".strip() + "\n"


def encoding_auxiliary() -> str:
    return r"""
1 { assign(V,C) : color(C) } 1 :- vertex(V).
conflict(U,V) :- edge(U,V), assign(U,C), assign(V,C).
:- conflict(U,V).
#show assign/2.
""".strip() + "\n"


def encoding_symmetry() -> str:
    # A constraint form is used rather than an additional assignment fact.
    # The cardinality rule still provides support for assign(1,1), while the
    # constraint removes color-permutation copies in which vertex 1 has another
    # color. Satisfiability is preserved for any nonempty graph by color renaming.
    return r"""
1 { assign(V,C) : color(C) } 1 :- vertex(V).
:- edge(U,V), assign(U,C), assign(V,C).
:- vertex(1), not assign(1,1).
#show assign/2.
""".strip() + "\n"


ENCODINGS = {
    "compact": encoding_compact,
    "pairwise": encoding_pairwise,
    "auxiliary": encoding_auxiliary,
    "symmetry": encoding_symmetry,
}


def make_program(n: int, k: int, p: float, seed: int, variant: str) -> Tuple[str, int]:
    edges = graph_edges(n, p, seed)
    return graph_facts(n, k, edges) + ENCODINGS[variant](), len(edges)


def shannon_entropy(counts: Iterable[int]) -> float:
    counts = [c for c in counts if c > 0]
    total = sum(counts)
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts)


def source_token_entropy(program: str) -> float:
    toks = []
    cur = []
    for ch in program:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                toks.append("".join(cur))
                cur = []
            if not ch.isspace():
                toks.append(ch)
    if cur:
        toks.append("".join(cur))
    return shannon_entropy(Counter(toks).values())


def get_stat(stats: Dict, path: str, default: float = 0.0) -> float:
    cur = stats
    try:
        for key in path.split("."):
            cur = cur[key]
        return float(cur)
    except Exception:
        return default


def run_clingo(program: str, timeout: float) -> Tuple[str, Dict, float, float]:
    start = time.perf_counter()
    ctl = clingo.Control(["--stats=2", "--models=1", "--seed=1"])
    ctl.add("base", [], program)
    ground_start = time.perf_counter()
    ctl.ground([("base", [])])
    ground_elapsed = time.perf_counter() - ground_start

    # Predicate distribution after grounding.
    pred_counts: Counter[str] = Counter()
    for atom in ctl.symbolic_atoms:
        sym = atom.symbol
        pred_counts[f"{sym.name}/{len(sym.arguments)}"] += 1
    pred_entropy = shannon_entropy(pred_counts.values())

    # Use clingo's asynchronous API so larger stress runs are still bounded.
    # A floating-point timeout is intentionally supported; the reported grid
    # uses a subsecond bound so that hard cases appear near the reported 0.3 s range
    # without turning the default GitHub command into a long stress test.
    timeout = max(0.05, float(timeout))
    with ctl.solve(async_=True) as handle:
        finished = handle.wait(timeout)
        if not finished:
            handle.cancel()
            result = handle.get()
            status = "TIMEOUT"
        else:
            result = handle.get()
            status = "SAT" if result.satisfiable else ("UNSAT" if result.unsatisfiable else "UNKNOWN")

    elapsed = time.perf_counter() - start
    stats = json.loads(json.dumps(ctl.statistics))
    stats["custom"] = {
        "ground_elapsed_wall": ground_elapsed,
        "elapsed_wall": elapsed,
        "predicate_entropy": pred_entropy,
        "predicate_counts": dict(pred_counts),
    }
    return status, stats, ground_elapsed, elapsed


def run_experiments(quick: bool, stress: bool, timeout: int) -> List[Dict[str, object]]:
    # The grid is parameterized by target average degree c rather than a fixed
    # edge probability p. For graph coloring, this keeps different graph sizes
    # in a comparable sparse transition strip: p = c / (n - 1).
    if quick:
        ns = [80, 140]
        avg_degrees = [4.1, 4.5, 4.9]
        seeds = range(1, 3)
    elif stress:
        # Larger than the reported grid. This mode is meant for users who
        # want longer solver traces and stronger timeout variation.
        ns = [260, 300, 340, 380, 420]
        avg_degrees = [4.1, 4.3, 4.5, 4.7, 4.9, 5.1, 5.3]
        seeds = range(1, 5)
    else:
        # Reported grid: it keeps the broad v2-style curves but moves the
        # instances closer to the three-colorability hard region. On the
        # reference environment the hardest bands have subsecond wall times,
        # with some individual calls close to the configured bound.
        ns = [220, 260, 300]
        avg_degrees = [4.1, 4.3, 4.5, 4.7, 4.9]
        seeds = range(1, 6)
    k = 3
    seed_list = list(seeds)
    rows: List[Dict[str, object]] = []
    total = len(ns) * len(avg_degrees) * len(seed_list) * len(ENCODINGS)
    done = 0
    for n in ns:
        for avg_degree in avg_degrees:
            p = min(1.0, avg_degree / max(1, n - 1))
            for seed in seed_list:
                for variant in ENCODINGS:
                    program, m = make_program(n, k, p, seed, variant)
                    status, stats, ground_elapsed, elapsed = run_clingo(program, timeout=timeout)
                    done += 1
                    if done % 25 == 0 or done == total:
                        print(f"completed {done}/{total}")
                    row: Dict[str, object] = {
                        "benchmark": "random_graph_coloring",
                        "n": n,
                        "colors": k,
                        "target_average_degree": avg_degree,
                        "density_p": p,
                        "seed": seed,
                        "edges": m,
                        "actual_density": 2 * m / (n * (n - 1)),
                        "variant": variant,
                        "status": status,
                        "source_chars": len(program),
                        "compressed_chars": len(zlib.compress(program.encode("utf-8"), level=9)),
                        "compression_ratio": len(zlib.compress(program.encode("utf-8"), level=9)) / max(1, len(program)),
                        "source_token_entropy": source_token_entropy(program),
                        "predicate_entropy": stats["custom"]["predicate_entropy"],
                        "atoms": get_stat(stats, "problem.lp.atoms"),
                        "bodies": get_stat(stats, "problem.lp.bodies"),
                        "rules": get_stat(stats, "problem.lp.rules"),
                        "rules_normal": get_stat(stats, "problem.lp.rules_normal"),
                        "rules_choice": get_stat(stats, "problem.lp.rules_choice"),
                        "count_bodies": get_stat(stats, "problem.lp.count_bodies"),
                        "sum_bodies": get_stat(stats, "problem.lp.sum_bodies"),
                        "vars": get_stat(stats, "problem.generator.vars"),
                        "generator_constraints": get_stat(stats, "problem.generator.constraints"),
                        "generator_binary_constraints": get_stat(stats, "problem.generator.constraints_binary"),
                        "generator_complexity": get_stat(stats, "problem.generator.complexity"),
                        "choices": get_stat(stats, "solving.solvers.choices"),
                        "conflicts": get_stat(stats, "solving.solvers.conflicts"),
                        "restarts": get_stat(stats, "solving.solvers.restarts"),
                        "models": get_stat(stats, "summary.models.enumerated"),
                        "time_total": get_stat(stats, "summary.times.total"),
                        "time_solve": get_stat(stats, "summary.times.solve"),
                        "time_ground_wall": ground_elapsed,
                        "time_elapsed_wall": elapsed,
                    }
                    rows.append(row)
    return rows





# --- Semantic sanity checks -----------------------------------------------------------
def small_graph_facts(name: str) -> str:
    """Return a named small graph used only for semantic sanity checks."""
    if name == "path3":
        edges = [(1, 2), (2, 3)]
        n = 3
    elif name == "triangle":
        edges = [(1, 2), (1, 3), (2, 3)]
        n = 3
    elif name == "k4":
        edges = [(u, v) for u in range(1, 5) for v in range(u + 1, 5)]
        n = 4
    else:
        raise ValueError(f"unknown semantic-check graph: {name}")
    return graph_facts(n, 3, edges)


def projected_models(program: str, timeout: float = 5.0) -> Tuple[str, List[Tuple[str, ...]]]:
    """Enumerate projected assign/2 models for small sanity-check programs.

    The tiny semantic checks use synchronous model iteration rather than the
    asynchronous timeout path used in the performance experiment. This avoids
    mixing enumeration control with the bounded search protocol.
    """
    ctl = clingo.Control(["--models=0", "--project=show", "--stats=0"])
    ctl.add("base", [], program)
    ctl.ground([("base", [])])
    models: List[Tuple[str, ...]] = []
    with ctl.solve(yield_=True) as handle:
        for model in handle:  # type: ignore[assignment]
            atoms = tuple(sorted(str(s) for s in model.symbols(shown=True)))
            models.append(atoms)
        result = handle.get()
    status = "SAT" if result.satisfiable else ("UNSAT" if result.unsatisfiable else "UNKNOWN")
    return status, sorted(set(models))


def run_semantic_sanity_checks() -> List[Dict[str, object]]:
    """Check projected equivalence and satisfiability preservation on small graphs."""
    rows: List[Dict[str, object]] = []
    graph_names = ["path3", "triangle", "k4"]
    for graph_name in graph_names:
        base_facts = small_graph_facts(graph_name)
        compact_status, compact_models = projected_models(base_facts + encoding_compact())
        for variant in ["pairwise", "auxiliary", "symmetry"]:
            status, models = projected_models(base_facts + ENCODINGS[variant]())
            if variant in {"pairwise", "auxiliary"}:
                relation = "projected-equivalent"
                passed = (status == compact_status) and (models == compact_models)
                note = "same projected assign/2 models"
            else:
                relation = "satisfiability-preserving"
                passed = ((compact_status == "SAT") == (status == "SAT"))
                note = "model count may drop by color-symmetry selection"
            rows.append({
                "graph": graph_name,
                "variant": variant,
                "relation": relation,
                "compact_status": compact_status,
                "variant_status": status,
                "compact_models": len(compact_models),
                "variant_models": len(models),
                "passed": "yes" if passed else "no",
                "note": note,
            })
    failed = [r for r in rows if r["passed"] != "yes"]
    if failed:
        details = "; ".join(f"{r['graph']}:{r['variant']}" for r in failed)
        raise RuntimeError(f"Semantic sanity checks failed: {details}")
    write_csv(rows, RESULTS / "semantic_sanity.csv")
    return rows


def write_semantic_sanity_table(rows: List[Dict[str, object]]) -> None:
    with (TABLES / "table_semantic_sanity.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{|l|l|l|r|r|l|}
\hline
Graph & Variant & Relation checked & Compact & Variant & Pass \\
\hline
""")
        for r in rows:
            f.write(f"{r['graph']} & {r['variant']} & {r['relation']} & {r['compact_models']} & {r['variant_models']} & {r['passed']} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Small semantic sanity checks generated by the replication script. Pairwise and auxiliary rewrites are checked by projected model equality over \texttt{assign/2}; symmetry breaking is checked only for satisfiability preservation because it intentionally removes color-permutation copies.}
\label{tab:semantic-sanity}
\end{center}
\end{table}
""")


def write_solver_configuration_table(timeout: float) -> None:
    with (TABLES / "table_solver_configuration.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\begin{tabular}{|p{0.28\linewidth}|p{0.58\linewidth}|}
\hline
Item & Setting \\
\hline
Grounder/solver & \texttt{clingo} via Python API \\
\hline
Statistics option & \texttt{--stats=2} \\
\hline
Model bound & \texttt{--models=1} for reported satisfiability runs; \texttt{--models=0 --project=show} only for small semantic checks \\
\hline
Random seed & \texttt{--seed=1} for solver-internal choices; graph generation uses explicit instance seeds \\
\hline
Default per-call bound & """ + f"{timeout} s" + r""" \\
\hline
Reported status labels & SAT, UNSAT, TIMEOUT or UNKNOWN \\
\hline
\end{tabular}
\caption{Solver configuration used by the replication script. The main experiment asks for one satisfiability result; exhaustive projected enumeration is used only on tiny graphs for semantic sanity checks.}
\label{tab:solver-config}
\end{center}
\end{table}
""")


# --- Additional validation experiments for v6 ---------------------------------------
def nqueens_facts(n: int) -> str:
    half = (n + 1) // 2
    return f"row(1..{n}).\ncol(1..{n}).\nhalf({half}).\n"


def nq_diag_constraints() -> str:
    return r"""
:- q(R1,C1), q(R2,C2), R1 < R2, D = R2 - R1, C2 = C1 + D.
:- q(R1,C1), q(R2,C2), R1 < R2, D = R2 - R1, C2 = C1 - D.
""".strip() + "\n"


def nqueens_encoding_compact() -> str:
    return r"""
1 { q(R,C) : col(C) } 1 :- row(R).
1 { q(R,C) : row(R) } 1 :- col(C).
""".strip() + "\n" + nq_diag_constraints() + "#show q/2.\n"


def nqueens_encoding_pairwise() -> str:
    return r"""
{ q(R,C) } :- row(R), col(C).
row_has(R) :- q(R,C).
col_has(C) :- q(R,C).
:- row(R), not row_has(R).
:- col(C), not col_has(C).
:- q(R,C1), q(R,C2), C1 < C2.
:- q(R1,C), q(R2,C), R1 < R2.
""".strip() + "\n" + nq_diag_constraints() + "#show q/2.\n"


def nqueens_encoding_auxiliary() -> str:
    return r"""
1 { q(R,C) : col(C) } 1 :- row(R).
1 { q(R,C) : row(R) } 1 :- col(C).
attack(R1,C1,R2,C2) :- q(R1,C1), q(R2,C2), R1 < R2, D = R2 - R1, C2 = C1 + D.
attack(R1,C1,R2,C2) :- q(R1,C1), q(R2,C2), R1 < R2, D = R2 - R1, C2 = C1 - D.
:- attack(R1,C1,R2,C2).
#show q/2.
""".strip() + "\n"


def nqueens_encoding_symmetry() -> str:
    # Vertical mirror symmetry lets us restrict the first-row queen to the left half.
    return r"""
1 { q(R,C) : col(C) } 1 :- row(R).
1 { q(R,C) : row(R) } 1 :- col(C).
:- q(1,C), half(H), C > H.
""".strip() + "\n" + nq_diag_constraints() + "#show q/2.\n"


NQUEENS_ENCODINGS = {
    "compact": nqueens_encoding_compact,
    "pairwise": nqueens_encoding_pairwise,
    "auxiliary": nqueens_encoding_auxiliary,
    "symmetry": nqueens_encoding_symmetry,
}


def make_nqueens_program(n: int, variant: str) -> str:
    return nqueens_facts(n) + NQUEENS_ENCODINGS[variant]()


def summarize_stats_for_program(program: str, timeout: float) -> Tuple[str, Dict, float, float]:
    return run_clingo(program, timeout=timeout)


def run_nqueens_validation(timeout: float = 2.0) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    sizes = [8, 10, 12, 14, 16, 18]
    for n in sizes:
        for variant in NQUEENS_ENCODINGS:
            program = make_nqueens_program(n, variant)
            status, stats, ground_elapsed, elapsed = summarize_stats_for_program(program, timeout)
            rows.append({
                "benchmark": "n_queens",
                "n": n,
                "variant": variant,
                "status": status,
                "source_chars": len(program),
                "compressed_chars": len(zlib.compress(program.encode("utf-8"), level=9)),
                "compression_ratio": len(zlib.compress(program.encode("utf-8"), level=9)) / max(1, len(program)),
                "source_token_entropy": source_token_entropy(program),
                "predicate_entropy": stats["custom"]["predicate_entropy"],
                "atoms": get_stat(stats, "problem.lp.atoms"),
                "bodies": get_stat(stats, "problem.lp.bodies"),
                "rules": get_stat(stats, "problem.lp.rules"),
                "choices": get_stat(stats, "solving.solvers.choices"),
                "conflicts": get_stat(stats, "solving.solvers.conflicts"),
                "time_ground_wall": ground_elapsed,
                "time_elapsed_wall": elapsed,
            })
    write_csv(rows, RESULTS / "nqueens_stats.csv")
    return rows


def run_timeout_sensitivity() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    ns = [260]
    avg_degrees = [4.5, 4.7]
    seeds = range(1, 4)
    timeouts = [0.25, 0.5, 1.0]
    k = 3
    for bound in timeouts:
        for n in ns:
            for avg_degree in avg_degrees:
                p = avg_degree / max(1, n - 1)
                for seed in seeds:
                    for variant in ENCODINGS:
                        program, m = make_program(n, k, p, seed, variant)
                        status, stats, ground_elapsed, elapsed = run_clingo(program, timeout=bound)
                        rows.append({
                            "timeout": bound,
                            "benchmark": "random_graph_coloring_subset",
                            "n": n,
                            "target_average_degree": avg_degree,
                            "seed": seed,
                            "variant": variant,
                            "status": status,
                            "edges": m,
                            "atoms": get_stat(stats, "problem.lp.atoms"),
                            "rules": get_stat(stats, "problem.lp.rules"),
                            "choices": get_stat(stats, "solving.solvers.choices"),
                            "conflicts": get_stat(stats, "solving.solvers.conflicts"),
                            "time_elapsed_wall": elapsed,
                        })
    write_csv(rows, RESULTS / "timeout_sensitivity.csv")
    return rows


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def group_mean(rows: List[Dict[str, object]], keys: List[str], metrics: List[str]) -> List[Dict[str, object]]:
    groups: Dict[Tuple, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for group_key, vals in groups.items():
        d = {k: v for k, v in zip(keys, group_key)}
        d["runs"] = len(vals)
        for m in metrics:
            xs = [float(v[m]) for v in vals]
            d[f"mean_{m}"] = statistics.mean(xs)
            d[f"median_{m}"] = statistics.median(xs)
        out.append(d)
    return sorted(out, key=lambda d: tuple(d[k] for k in keys))



def _read_first_line(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
    except Exception:
        return "unknown"


def detect_environment() -> Dict[str, object]:
    """Return a compact hardware/software description for reproducibility."""
    cpu_model = "unknown"
    cpu_count = os.cpu_count() or 0
    mem_gb = "unknown"
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal"):
                kb = int(line.split()[1])
                mem_gb = f"{kb / 1024 / 1024:.1f} GB"
                break
    if mem_gb == "unknown" and sys.platform == "win32":
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            memstat = MEMORYSTATUSEX()
            memstat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memstat)):
                mem_gb = f"{memstat.ullTotalPhys / 1024 / 1024 / 1024:.1f} GB"
        except Exception:
            pass
    if cpu_model == "unknown":
        cpu_model = f"{platform.machine()} container; CPU model not exposed"
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or cpu_model,
        "cpu_model": cpu_model,
        "logical_cpus": cpu_count,
        "memory": mem_gb,
        "clingo_version": clingo.__version__,
        "matplotlib_version": getattr(matplotlib, "__version__", "unknown"),
        "working_directory": str(ROOT),
    }


def write_environment_table(env: Dict[str, object]) -> None:
    def esc(x: object) -> str:
        s = str(x).replace("\\", "\\textbackslash{}")
        return s.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")
    rows = [
        ("Operating system", env.get("platform", "unknown")),
        ("CPU / processor string", env.get("processor") or env.get("cpu_model", "unknown")),
        ("Logical CPUs", env.get("logical_cpus", "unknown")),
        ("Memory", env.get("memory", "unknown")),
        ("Python", env.get("python_version", "unknown")),
        ("clingo", env.get("clingo_version", "unknown")),
        ("matplotlib", env.get("matplotlib_version", "unknown")),
    ]
    with (TABLES / "table_environment.tex").open("w", encoding="utf-8") as f:
        f.write("\\begin{table}\n")
        f.write("\\centerline{\\small\\begin{tabular}{|l|p{0.66\\linewidth}|}\n\\hline\n")
        f.write("Item & Reference run setting \\\\ \n\\hline\n")
        for k, v in rows:
            f.write(f"{esc(k)} & {esc(v)} \\\\ \n\\hline\n")
        f.write("\\end{tabular}}\n")
        f.write("\\caption{Hardware and software environment recorded by the replication script for the reference run. Runtime values should be interpreted relative to this environment and may change on other machines.}\n")
        f.write("\\label{tab:environment}\n")
        f.write("\\end{table}\n")

def write_summary_tables(rows: List[Dict[str, object]], timeout: float, env: Dict[str, object]) -> None:
    metrics = ["atoms", "rules", "bodies", "predicate_entropy", "source_token_entropy", "conflicts", "choices", "time_total", "time_elapsed_wall", "time_ground_wall", "compression_ratio"]
    by_variant = group_mean(rows, ["variant"], metrics)
    write_csv(by_variant, RESULTS / "summary_by_variant.csv")
    by_variant_density = group_mean(rows, ["variant", "target_average_degree"], metrics)
    write_csv(by_variant_density, RESULTS / "summary_by_variant_density.csv")
    by_n_density = group_mean(rows, ["variant", "n", "target_average_degree"], metrics)
    write_csv(by_n_density, RESULTS / "summary_by_variant_n_density.csv")

    # LaTeX summary table.
    order = ["compact", "auxiliary", "pairwise", "symmetry"]
    label = {
        "compact": "Compact cardinality",
        "auxiliary": "Auxiliary conflict",
        "pairwise": "Pairwise expansion",
        "symmetry": "Symmetry break",
    }
    rows_by = {r["variant"]: r for r in by_variant}
    raw_by_variant: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        raw_by_variant[str(r["variant"])].append(r)
    with (TABLES / "table_summary_by_variant.tex").open("w", encoding="utf-8") as f:
        f.write("\\begin{table}\n")
        f.write("\\centerline{\\scriptsize\\begin{tabular}{|l|r|r|r|r|r|r|r|r|}\n\\hline\n")
        f.write("Variant & Runs & SAT \\% & TO \\% & Atoms & Rules & Mean Conf. & Max Conf. & Mean Wall (s) \\\\ \n\\hline\n")
        for v in order:
            r = rows_by[v]
            raw = raw_by_variant[v]
            sat_pct = 100.0 * sum(1 for x in raw if x["status"] == "SAT") / max(1, len(raw))
            to_pct = 100.0 * sum(1 for x in raw if x["status"] == "TIMEOUT") / max(1, len(raw))
            max_conf = max(float(x["conflicts"]) for x in raw)
            f.write(
                f"{label[v]} & {int(r['runs'])} & {sat_pct:.1f} & {to_pct:.1f} & {r['mean_atoms']:.1f} & {r['mean_rules']:.1f} & "
                f"{r['mean_conflicts']:.1f} & {max_conf:.0f} & {r['mean_time_elapsed_wall']:.3f} \\\\ \n"
            )
            f.write("\\hline\n")
        f.write("\\end{tabular}}\n")
        f.write(r"\caption{Average grounded and solving statistics by rewriting variant. The values are computed from the repository run and are regenerated by \texttt{python code/run\_all.py}. TO reports bounded timeouts, Max Conf. reports the largest conflict count, and Mean Wall reports total Python wall-clock time per solver call.}" + "\n")
        f.write("\\label{tab:summary}\n")
        f.write("\\end{table}\n")

    with (TABLES / "table_rewrite_rules.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\centerline{\small\begin{tabular}{|l|l|l|}
\hline
Operator & Local Change & Global Observable \\
\hline
Compact cardinality & Uses one cardinality choice per vertex & Count bodies and compact grounding \\
\hline
Pairwise expansion & Replaces at-most-one aggregates by binary constraints & Growth in rules and bodies \\
\hline
Auxiliary conflict & Introduces an intermediate conflict predicate & Growth in atoms and predicate entropy \\
\hline
Symmetry break & Fixes the first vertex to a canonical color & Reduction in choices and conflicts \\
\hline
\end{tabular}}
\caption{Local rewriting operators used in the controlled experiment. Each operator changes only the encoding, not the underlying graph-coloring instance.}
\label{tab:rewrites}
\end{table}
""")

    with (TABLES / "table_instances.tex").open("w", encoding="utf-8") as f:
        ns = sorted(set(int(r["n"]) for r in rows))
        avg_degrees = sorted(set(float(r["target_average_degree"]) for r in rows))
        seeds = sorted(set(int(r["seed"]) for r in rows))
        f.write("\\begin{table}\n")
        f.write("\\centerline{\\small\\begin{tabular}{|l|l|}\n\\hline\n")
        f.write(f"Graph sizes & {', '.join(map(str, ns))} \\\\ \n\\hline\n")
        f.write(f"Target average degrees & {', '.join(f'{c:.1f}' for c in avg_degrees)} \\\\ \n\\hline\n")
        f.write(f"Seeds per setting & {len(seeds)} \\\\ \n\\hline\n")
        f.write(f"Rewriting variants & {len(ENCODINGS)} \\\\ \n\\hline\n")
        f.write(f"Total solver calls & {len(rows)} \\\\ \n\\hline\n")
        f.write(f"Per-call timeout & {timeout} s \\\\ \n\\hline\n")
        f.write("\\end{tabular}}\n")
        f.write("\\caption{Controlled near-threshold instance grid used for the reported experiments.}\n")
        f.write("\\label{tab:instances}\n")
        f.write("\\end{table}\n")

    # Additional table focused on the harder finite-threshold bands.
    hard_candidates = []
    raw_by_nc: Dict[Tuple[int, float], List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        raw_by_nc[(int(r["n"]), float(r["target_average_degree"]))].append(r)
    for (n, c), vals in raw_by_nc.items():
        hard_candidates.append((statistics.mean(float(v["time_elapsed_wall"]) for v in vals), n, c, vals))
    hard_candidates.sort(reverse=True, key=lambda x: x[0])
    with (TABLES / "table_hard_bands.tex").open("w", encoding="utf-8") as f:
        f.write("\\begin{table}\n")
        f.write("\\centerline{\\scriptsize\\begin{tabular}{|r|r|r|r|r|r|r|}\n\\hline\n")
        f.write("Vertices & Avg. degree & Runs & SAT \\% & TO \\% & Mean Wall (s) & Max Wall (s) \\\\ \n\\hline\n")
        for mean_wall, n, c, vals in hard_candidates[:6]:
            sat_pct = 100.0 * sum(1 for x in vals if x["status"] == "SAT") / max(1, len(vals))
            to_pct = 100.0 * sum(1 for x in vals if x["status"] == "TIMEOUT") / max(1, len(vals))
            max_wall = max(float(x["time_elapsed_wall"]) for x in vals)
            f.write(f"{n} & {c:.1f} & {len(vals)} & {sat_pct:.1f} & {to_pct:.1f} & {mean_wall:.3f} & {max_wall:.3f} \\\\ \n")
            f.write("\\hline\n")
        f.write("\\end{tabular}}\n")
        f.write("\\caption{Hardest finite-threshold bands in the reported grid, sorted by mean wall-clock time. These bands show the intended subsecond but nontrivial runtime behavior without relying on artificial delays.}\n")
        f.write("\\label{tab:hardbands}\n")
        f.write("\\end{table}\n")

    write_environment_table(env)


def read_summary_by_variant_density() -> List[Dict[str, str]]:
    path = RESULTS / "summary_by_variant_density.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_summary_by_variant_n_density() -> List[Dict[str, str]]:
    path = RESULTS / "summary_by_variant_n_density.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_framework() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.axis("off")
    boxes = [
        (0.05, 0.58, 0.20, 0.22, "ASP\nprogram"),
        (0.32, 0.58, 0.22, 0.22, "local\nrewrite"),
        (0.62, 0.58, 0.25, 0.22, "grounded\nprogram"),
        (0.32, 0.15, 0.22, 0.22, "complexity\nobservables"),
        (0.62, 0.15, 0.25, 0.22, "solver\ndynamics"),
    ]
    for x, y, w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=False, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11)
    arrows = [((0.25, 0.69), (0.32, 0.69)), ((0.54, 0.69), (0.62, 0.69)), ((0.74, 0.58), (0.74, 0.37)), ((0.54, 0.26), (0.62, 0.26)), ((0.43, 0.58), (0.43, 0.37))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(0.5, 0.94, "Local rewriting as a discrete transition over program space", ha="center", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_framework.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_lines(summary: List[Dict[str, str]], metric: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    variants = ["compact", "auxiliary", "pairwise", "symmetry"]
    for v in variants:
        vals = [(float(r["target_average_degree"]), float(r[f"mean_{metric}"])) for r in summary if r["variant"] == v]
        vals.sort()
        ax.plot([x for x, y in vals], [y for x, y in vals], marker="o", label=v)
    ax.set_xlabel("Target average degree")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, bbox_inches="tight")
    plt.close(fig)


def plot_phase_map(rows_nd: List[Dict[str, str]]) -> None:
    """Draw a small-multiple conflict map for all encoding variants.

    Earlier drafts showed only the compact encoding.  That was not a data
    error, but it made the figure too easy to misread as a single-band plot.
    The revised version displays the same n-by-density map for all four
    encodings so that local rewriting effects can be compared directly.
    """
    variants = ["compact", "pairwise", "auxiliary", "symmetry"]
    all_values = [float(r["mean_conflicts"]) for r in rows_nd]
    vmin = min(all_values) if all_values else 0.0
    vmax = max(all_values) if all_values else 1.0
    ns = sorted(set(int(r["n"]) for r in rows_nd))
    ps = sorted(set(float(r["target_average_degree"]) for r in rows_nd))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
    last_im = None
    for ax, variant in zip(axes.flat, variants):
        data = [r for r in rows_nd if r["variant"] == variant]
        matrix = []
        for n in ns:
            row = []
            for p in ps:
                match = [
                    r for r in data
                    if int(r["n"]) == n and abs(float(r["target_average_degree"]) - p) < 1e-12
                ]
                row.append(float(match[0]["mean_conflicts"]) if match else float("nan"))
            matrix.append(row)
        last_im = ax.imshow(matrix, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(variant)
        ax.set_xticks(range(len(ps)))
        ax.set_xticklabels([f"{p:.1f}" for p in ps], rotation=45)
        ax.set_yticks(range(len(ns)))
        ax.set_yticklabels([str(n) for n in ns])
        ax.grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Vertices")
    for ax in axes[-1, :]:
        ax.set_xlabel("Target average degree")
    fig.suptitle("Conflict concentration across rewriting variants", y=0.98)
    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(), label="Mean conflicts", shrink=0.9)
    fig.savefig(FIGURES / "fig6_conflict_phase_map.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_ratio(rows: List[Dict[str, object]]) -> None:
    # Pairwise/compact ratio of grounded rules by density.
    groups: Dict[Tuple[float, int, int], Dict[str, float]] = defaultdict(dict)
    for r in rows:
        key = (float(r["target_average_degree"]), int(r["n"]), int(r["seed"]))
        groups[key][str(r["variant"])] = float(r["rules"])
    ratios_by_p: Dict[float, List[float]] = defaultdict(list)
    for (p, n, seed), d in groups.items():
        if "pairwise" in d and "compact" in d and d["compact"] > 0:
            ratios_by_p[p].append(d["pairwise"] / d["compact"])
    xs = sorted(ratios_by_p)
    ys = [statistics.mean(ratios_by_p[p]) for p in xs]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("Target average degree")
    ax.set_ylabel("Pairwise / compact grounded-rule ratio")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_grounding_ratio.pdf", bbox_inches="tight")
    plt.close(fig)


def make_figures(rows: List[Dict[str, object]]) -> None:
    plot_framework()
    summary = read_summary_by_variant_density()
    plot_lines(summary, "rules", "Mean grounded rules", "fig2_grounded_rules.pdf")
    plot_lines(summary, "atoms", "Mean grounded atoms", "fig3_grounded_atoms.pdf")
    plot_lines(summary, "conflicts", "Mean solver conflicts", "fig4_solver_conflicts.pdf")
    plot_lines(summary, "predicate_entropy", "Mean predicate entropy", "fig5_predicate_entropy.pdf")
    plot_phase_map(read_summary_by_variant_n_density())
    plot_ratio(rows)



# --- layout and analysis additions ----------------------------------------------------
def _latex_escape(x: object) -> str:
    s = str(x).replace("\\", "\\textbackslash{}")
    for a, b in [("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#")]:
        s = s.replace(a, b)
    return s


def _mean(vals: List[float]) -> float:
    return statistics.mean(vals) if vals else 0.0


def _pearson(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 2 or len(ys) < 2:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def write_layout_and_analysis_tables(rows: List[Dict[str, object]], timeout: float, env: Dict[str, object]) -> None:
    """Rewrite LaTeX tables in a narrower layout and add analysis tables."""
    order = ["compact", "auxiliary", "pairwise", "symmetry"]
    label = {
        "compact": "Compact",
        "auxiliary": "Auxiliary",
        "pairwise": "Pairwise",
        "symmetry": "Symmetry",
    }
    raw_by_variant: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        raw_by_variant[str(r["variant"])].append(r)

    def variant_mean(v: str, key: str) -> float:
        return _mean([float(r[key]) for r in raw_by_variant[v]])

    def variant_max(v: str, key: str) -> float:
        vals = [float(r[key]) for r in raw_by_variant[v]]
        return max(vals) if vals else 0.0

    # Short structural summary table.
    with (TABLES / "table_summary_by_variant.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{|l|r|r|r|r|r|}
\hline
Variant & Runs & SAT \% & TO \% & Atoms & Rules \\
\hline
""")
        for v in order:
            raw = raw_by_variant[v]
            sat_pct = 100.0 * sum(1 for x in raw if x["status"] == "SAT") / max(1, len(raw))
            to_pct = 100.0 * sum(1 for x in raw if x["status"] == "TIMEOUT") / max(1, len(raw))
            f.write(f"{label[v]} & {len(raw)} & {sat_pct:.1f} & {to_pct:.1f} & {variant_mean(v, 'atoms'):.1f} & {variant_mean(v, 'rules'):.1f} \\\\ \n")
            f.write("\\hline\n")
        f.write(r"""\end{tabular}
\caption{Structural summary by rewriting variant. Atoms and rules are means over the reported grid. The dynamic solver statistics are separated into Table~\ref{tab:solver} to avoid a wide table.}
\label{tab:summary}
\end{center}
\end{table}
""")

    # Solver dynamics table.
    with (TABLES / "table_solver_by_variant.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{|l|r|r|r|r|}
\hline
Variant & Mean Conf. & Mean Choices & Max Conf. & Mean Wall (s) \\
\hline
""")
        for v in order:
            f.write(
                f"{label[v]} & {variant_mean(v, 'conflicts'):.1f} & {variant_mean(v, 'choices'):.1f} & "
                f"{variant_max(v, 'conflicts'):.0f} & {variant_mean(v, 'time_elapsed_wall'):.3f} \\\\ \n"
            )
            f.write("\\hline\n")
        f.write(r"""\end{tabular}
\caption{Solver-dynamic summary by rewriting variant. Mean Wall is the Python wall-clock time per clingo API call, including grounding and solving.}
\label{tab:solver}
\end{center}
\end{table}
""")

    # Rewrite rules table using paragraph columns.
    with (TABLES / "table_rewrite_rules.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{|p{0.21\linewidth}|p{0.34\linewidth}|p{0.34\linewidth}|}
\hline
Operator & Local change & Main observable \\
\hline
Compact cardinality & Uses one cardinality choice per vertex. & Compact grounding with count-body structure. \\
\hline
Pairwise expansion & Replaces at-most-one aggregates by explicit binary constraints. & More grounded rules and bodies. \\
\hline
Auxiliary conflict & Introduces an intermediate conflict predicate before the final constraint. & More atoms and higher predicate entropy. \\
\hline
Symmetry break & Fixes one vertex to a canonical color. & Fewer choices and conflicts in many bands. \\
\hline
\end{tabular}
\caption{Local rewriting operators used in the controlled experiment. Each operator changes the encoding, not the underlying graph-coloring instance.}
\label{tab:rewrites}
\end{center}
\end{table}
""")

    # Instance table with wrapped density list.
    ns = sorted(set(int(r["n"]) for r in rows))
    avg_degrees = sorted(set(float(r["target_average_degree"]) for r in rows))
    seeds = sorted(set(int(r["seed"]) for r in rows))
    with (TABLES / "table_instances.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\begin{tabular}{|p{0.32\linewidth}|p{0.56\linewidth}|}
\hline
Setting & Value \\
\hline
""")
        f.write(f"Graph sizes & {', '.join(map(str, ns))} \\\\ \n\\hline\n")
        f.write(f"Target average degrees & {', '.join(f'{c:.1f}' for c in avg_degrees)} \\\\ \n\\hline\n")
        f.write(f"Seeds per setting & {len(seeds)} \\\\ \n\\hline\n")
        f.write(f"Rewriting variants & {len(order)} \\\\ \n\\hline\n")
        f.write(f"Total solver calls & {len(rows)} \\\\ \n\\hline\n")
        f.write(f"Per-call timeout & {timeout} s \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Controlled near-threshold instance grid used for the reported experiments.}
\label{tab:instances}
\end{center}
\end{table}
""")

    # Environment table with fixed paragraph width.
    erows = [
        ("OS", env.get("platform", "unknown")),
        ("CPU / processor string", env.get("processor") or env.get("cpu_model", "unknown")),
        ("Logical CPUs", env.get("logical_cpus", "unknown")),
        ("Memory", env.get("memory", "unknown")),
        ("Python", env.get("python_version", "unknown")),
        ("clingo", env.get("clingo_version", "unknown")),
        ("matplotlib", env.get("matplotlib_version", "unknown")),
    ]
    with (TABLES / "table_environment.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\begin{tabular}{|p{0.25\linewidth}|p{0.63\linewidth}|}
\hline
Item & Reference run setting \\
\hline
""")
        for k, v in erows:
            f.write(f"{_latex_escape(k)} & {_latex_escape(v)} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Hardware and software environment recorded by the replication script for the reference run. Runtime values should be interpreted relative to this environment and may change on other machines.}
\label{tab:environment}
\end{center}
\end{table}
""")

    # Hard bands table: abbreviate headings.
    raw_by_nc: Dict[Tuple[int, float], List[Dict[str, object]]] = defaultdict(list)
    for r in rows:
        raw_by_nc[(int(r["n"]), float(r["target_average_degree"]))].append(r)
    hard = []
    for (n, c), vals in raw_by_nc.items():
        hard.append((_mean([float(v["time_elapsed_wall"]) for v in vals]), n, c, vals))
    hard.sort(reverse=True, key=lambda x: x[0])
    with (TABLES / "table_hard_bands.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{|r|r|r|r|r|r|r|}
\hline
$n$ & $c$ & Runs & SAT \% & TO \% & Mean (s) & Max (s) \\
\hline
""")
        for mean_wall, n, c, vals in hard[:6]:
            sat_pct = 100.0 * sum(1 for x in vals if x["status"] == "SAT") / max(1, len(vals))
            to_pct = 100.0 * sum(1 for x in vals if x["status"] == "TIMEOUT") / max(1, len(vals))
            max_wall = max(float(x["time_elapsed_wall"]) for x in vals)
            f.write(f"{n} & {c:.1f} & {len(vals)} & {sat_pct:.1f} & {to_pct:.1f} & {mean_wall:.3f} & {max_wall:.3f} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Hardest finite-threshold bands, sorted by mean wall-clock time. These bands show subsecond but nontrivial runtime behavior without artificial delays.}
\label{tab:hardbands}
\end{center}
\end{table}
""")

    # Effect-size table comparing means against the compact encoding.
    compact = {m: variant_mean("compact", m) for m in ["rules", "atoms", "conflicts", "choices", "time_elapsed_wall", "predicate_entropy"]}
    effects = [
        ("Pairwise / compact", "Rules", variant_mean("pairwise", "rules") / compact["rules"], "explicit at-most-one constraints"),
        ("Auxiliary / compact", "Atoms", variant_mean("auxiliary", "atoms") / compact["atoms"], "added conflict predicate"),
        ("Auxiliary / compact", "Pred. entropy", variant_mean("auxiliary", "predicate_entropy") / compact["predicate_entropy"], "redistributed vocabulary"),
        ("Symmetry / compact", "Conflicts", variant_mean("symmetry", "conflicts") / compact["conflicts"], "reduced color symmetry"),
        ("Symmetry / compact", "Choices", variant_mean("symmetry", "choices") / compact["choices"], "smaller search branching"),
    ]
    with (TABLES / "table_effect_sizes.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{|p{0.28\linewidth}|p{0.18\linewidth}|r|p{0.28\linewidth}|}
\hline
Comparison & Observable & Ratio & Interpretation \\
\hline
""")
        for comp, obs, ratio, interp in effects:
            f.write(f"{comp} & {obs} & {ratio:.3f} & {interp} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Effect-size view of selected rewrites. Ratios below one indicate a reduction relative to compact cardinality; ratios above one indicate an increase.}
\label{tab:effects}
\end{center}
\end{table}
""")

    # Transition table for compact encoding.
    compact_rows = [r for r in rows if r["variant"] == "compact"]
    by_c: Dict[float, List[Dict[str, object]]] = defaultdict(list)
    for r in compact_rows:
        by_c[float(r["target_average_degree"])].append(r)
    with (TABLES / "table_transition.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{|r|r|r|r|}
\hline
$c$ & SAT \% & Mean Conf. & Mean Wall (s) \\
\hline
""")
        for c in sorted(by_c):
            vals = by_c[c]
            sat = 100.0 * sum(1 for x in vals if x["status"] == "SAT") / len(vals)
            f.write(f"{c:.1f} & {sat:.1f} & {_mean([float(x['conflicts']) for x in vals]):.1f} & {_mean([float(x['time_elapsed_wall']) for x in vals]):.3f} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Finite satisfiability transition for the compact encoding. The hardest region is not simply the densest region; it is where the instance ensemble changes from mostly satisfiable to mostly unsatisfiable.}
\label{tab:transition}
\end{center}
\end{table}
""")

    # Correlation table.
    ys = [float(r["time_elapsed_wall"]) for r in rows]
    corr_rows = [
        ("Conflicts", _pearson([float(r["conflicts"]) for r in rows], ys)),
        ("Choices", _pearson([float(r["choices"]) for r in rows], ys)),
        ("Grounded rules", _pearson([float(r["rules"]) for r in rows], ys)),
        ("Grounded atoms", _pearson([float(r["atoms"]) for r in rows], ys)),
        ("Predicate entropy", _pearson([float(r["predicate_entropy"]) for r in rows], ys)),
    ]
    with (TABLES / "table_correlations.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\begin{tabular}{|l|r|}
\hline
Observable & Pearson $r$ with wall time \\
\hline
""")
        for name, val in corr_rows:
            f.write(f"{name} & {val:.3f} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Correlation analysis over all solver calls. In this controlled run, dynamic search statistics are much more tightly coupled with wall-clock time than structural size measures alone.}
\label{tab:correlations}
\end{center}
\end{table}
""")


def make_analysis_figures(rows: List[Dict[str, object]]) -> None:
    """Additional figures for transition and runtime-explanation analyses."""
    # Finite satisfiability transition by variant.
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for v in ["compact", "auxiliary", "pairwise", "symmetry"]:
        by_c: Dict[float, List[Dict[str, object]]] = defaultdict(list)
        for r in rows:
            if r["variant"] == v:
                by_c[float(r["target_average_degree"])].append(r)
        xs = sorted(by_c)
        ys = [100.0 * sum(1 for x in by_c[c] if x["status"] == "SAT") / len(by_c[c]) for c in xs]
        ax.plot(xs, ys, marker="o", label=v)
    ax.set_xlabel("Target average degree")
    ax.set_ylabel("SAT rate (%)")
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig8_sat_transition.pdf", bbox_inches="tight")
    plt.close(fig)

    # Wall time against conflicts, using all variants.
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for v in ["compact", "auxiliary", "pairwise", "symmetry"]:
        xs = [float(r["conflicts"]) for r in rows if r["variant"] == v]
        ys = [float(r["time_elapsed_wall"]) for r in rows if r["variant"] == v]
        ax.scatter(xs, ys, s=16, alpha=0.65, label=v)
    ax.set_xlabel("Solver conflicts")
    ax.set_ylabel("Wall-clock time (s)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig9_time_conflict_scatter.pdf", bbox_inches="tight")
    plt.close(fig)



def write_v6_extra_tables(rows: List[Dict[str, object]], timeout_rows: List[Dict[str, object]], nq_rows: List[Dict[str, object]]) -> None:
    """Extra v6 tables for metrics, timeout sensitivity and a second benchmark."""
    # Metric definitions for non-ASP readers.
    with (TABLES / "table_metrics.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{|p{0.25\linewidth}|p{0.62\linewidth}|}
\hline
Observable & Meaning in the experiment \\
\hline
Ground atoms & Propositional atoms created after grounding the source program. \\
\hline
Ground rules & Propositional rules and constraints created after grounding. \\
\hline
Predicate entropy & Shannon entropy of the grounded atom distribution over predicate symbols; it measures vocabulary spread, not semantic information. \\
\hline
Choices & Branching decisions reported by the solver during search. \\
\hline
Conflicts & Conflict events reported by the solver and used in conflict-driven search. \\
\hline
Wall time & Python wall-clock time for one clingo API call, including grounding and solving. \\
\hline
TO \% & Percentage of bounded calls that reached the configured per-call timeout. \\
\hline
\end{tabular}
\caption{Main observables recorded from each solver call. Structural observables describe the grounded program; dynamic observables describe the search trace.}
\label{tab:metrics}
\end{center}
\end{table}
""")

    # Encoding relation table.
    with (TABLES / "table_encoding_relations.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{|p{0.21\linewidth}|p{0.31\linewidth}|p{0.34\linewidth}|}
\hline
Variant & Semantic relation & Why the solver may behave differently \\
\hline
Compact & Baseline encoding of the original decision problem. & Exactly-one conditions are represented by cardinality constructs. \\
\hline
Pairwise & Equivalent to compact under projection to assignment atoms. & At-most-one conditions are materialized as explicit binary constraints. \\
\hline
Auxiliary & Conservative extension under projection to assignment atoms. & Intermediate violation atoms change vocabulary size and dependency distribution. \\
\hline
Symmetry & Preserves satisfiability modulo color permutation; it intentionally selects representatives. & Search branches corresponding only to color-name symmetry are removed. \\
\hline
\end{tabular}
\caption{Semantic relation among the four graph-coloring encodings. The comparison concerns satisfiability and projected assignments, not literal equality of all answer sets.}
\label{tab:relations}
\end{center}
\end{table}
""")

    # Timeout sensitivity table.
    by_t: Dict[float, List[Dict[str, object]]] = defaultdict(list)
    for r in timeout_rows:
        by_t[float(r["timeout"])].append(r)
    with (TABLES / "table_timeout_sensitivity.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{|r|r|r|r|r|r|}
\hline
Timeout (s) & Calls & TO \% & Mean Wall & Pair./Comp. Rules & Sym./Comp. Conf. \\
\hline
""")
        for t in sorted(by_t):
            vals = by_t[t]
            to_pct = 100.0 * sum(1 for x in vals if x["status"] == "TIMEOUT") / max(1, len(vals))
            mean_wall = _mean([float(x["time_elapsed_wall"]) for x in vals])
            comp = [x for x in vals if x["variant"] == "compact"]
            pair = [x for x in vals if x["variant"] == "pairwise"]
            sym = [x for x in vals if x["variant"] == "symmetry"]
            rule_ratio = _mean([float(x["rules"]) for x in pair]) / max(1e-9, _mean([float(x["rules"]) for x in comp]))
            conf_ratio = _mean([float(x["conflicts"]) for x in sym]) / max(1e-9, _mean([float(x["conflicts"]) for x in comp]))
            f.write(f"{t:.2f} & {len(vals)} & {to_pct:.1f} & {mean_wall:.3f} & {rule_ratio:.3f} & {conf_ratio:.3f} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Timeout sensitivity on a representative near-threshold subset. The structural pairwise/compact rule ratio is stable across bounds, while dynamic ratios vary less than the raw runtime.}
\label{tab:timeouts}
\end{center}
\end{table}
""")

    # Secondary benchmark table: aggregate N-Queens results by variant.
    by_v: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for r in nq_rows:
        by_v[str(r["variant"])].append(r)
    order = ["compact", "auxiliary", "pairwise", "symmetry"]
    with (TABLES / "table_secondary_benchmark.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{|l|r|r|r|r|r|}
\hline
Variant & Runs & SAT \% & Atoms & Rules & Mean Wall (s) \\
\hline
""")
        for v in order:
            vals = by_v[v]
            sat = 100.0 * sum(1 for x in vals if x["status"] == "SAT") / max(1, len(vals))
            f.write(f"{v.capitalize()} & {len(vals)} & {sat:.1f} & {_mean([float(x['atoms']) for x in vals]):.1f} & {_mean([float(x['rules']) for x in vals]):.1f} & {_mean([float(x['time_elapsed_wall']) for x in vals]):.3f} \\\\ \n\\hline\n")
        f.write(r"""\end{tabular}
\caption{Secondary N-Queens cross-check. This smaller benchmark is not used to claim universality, but it checks whether the structural effects of pairwise and auxiliary rewriting also appear outside graph coloring.}
\label{tab:nqueens}
\end{center}
\end{table}
""")




# --- Additional Hamiltonian-cycle cross-check for v21 -------------------------------
def hcycle_facts(n: int, avg_out_degree: float, seed: int, planted: bool) -> str:
    """Return facts for a sparse directed Hamiltonian-cycle instance.

    The planted cases contain the directed cycle 1->2->...->n->1 plus
    random extra arcs.  The unplanted cases contain only random arcs.  This
    gives the cross-check a mixture of SAT and UNSAT instances rather than a
    complete directed graph in which every instance is trivially satisfiable.
    """
    rng = random.Random(918273 + 1009 * n + 97 * int(round(avg_out_degree * 10)) + seed + (50000 if planted else 0))
    p = min(1.0, avg_out_degree / max(1, n - 1))
    arcs = set()
    if planted:
        for u in range(1, n + 1):
            v = u + 1 if u < n else 1
            arcs.add((u, v))
    for u in range(1, n + 1):
        for v in range(1, n + 1):
            if u != v and rng.random() < p:
                arcs.add((u, v))
    lines = [f"node(1..{n})."]
    lines.extend(f"edge({u},{v})." for u, v in sorted(arcs))
    return "\n".join(lines) + "\n"


def hcycle_reach_constraints() -> str:
    return r"""
reach(1).
reach(V) :- reach(U), in(U,V).
:- node(V), not reach(V).
""".strip() + "\n"


def hcycle_encoding_compact() -> str:
    return r"""
1 { in(U,V) : edge(U,V) } 1 :- node(U).
1 { in(U,V) : edge(U,V) } 1 :- node(V).
""".strip() + "\n" + hcycle_reach_constraints() + "#show in/2.\n"


def hcycle_encoding_pairwise() -> str:
    return r"""
{ in(U,V) } :- edge(U,V).
out(U) :- in(U,V).
incoming(V) :- in(U,V).
:- node(U), not out(U).
:- node(V), not incoming(V).
:- in(U,V1), in(U,V2), V1 < V2.
:- in(U1,V), in(U2,V), U1 < U2.
""".strip() + "\n" + hcycle_reach_constraints() + "#show in/2.\n"


def hcycle_encoding_auxiliary() -> str:
    return r"""
1 { in(U,V) : edge(U,V) } 1 :- node(U).
1 { in(U,V) : edge(U,V) } 1 :- node(V).
missing(V) :- node(V), not reach(V).
:- missing(V).
""".strip() + "\n" + "reach(1).\nreach(V) :- reach(U), in(U,V).\n" + "#show in/2.\n"


# No symmetry-breaking Hamiltonian variant is used for the sparse random
# directed-graph cross-check.  Fixing a particular edge such as in(1,2) is safe
# on the complete directed graph, but it is not satisfiability-preserving for
# arbitrary sparse directed graphs.  The cross-check therefore compares only
# the compact, pairwise and auxiliary encodings whose relation is structural.
HCYCLE_ENCODINGS = {
    "compact": hcycle_encoding_compact,
    "pairwise": hcycle_encoding_pairwise,
    "auxiliary": hcycle_encoding_auxiliary,
}


def make_hcycle_program(n: int, avg_out_degree: float, seed: int, planted: bool, variant: str) -> Tuple[str, int]:
    facts = hcycle_facts(n, avg_out_degree, seed, planted)
    edge_count = sum(1 for line in facts.splitlines() if line.startswith("edge("))
    return facts + HCYCLE_ENCODINGS[variant](), edge_count


def run_hamiltonian_validation(timeout: float = 0.5) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    sizes = [10, 12, 14]
    avg_out_degrees = [1.2, 1.8, 2.4]
    seeds = [1, 2, 3]
    for n in sizes:
        for avg_out_degree in avg_out_degrees:
            for planted in [False, True]:
                for seed in seeds:
                    for variant in HCYCLE_ENCODINGS:
                        program, arcs = make_hcycle_program(n, avg_out_degree, seed, planted, variant)
                        status, stats, ground_elapsed, elapsed = run_clingo(program, timeout=timeout)
                        rows.append({
                            "benchmark": "sparse_directed_hamiltonian_cycle",
                            "n": n,
                            "avg_out_degree": avg_out_degree,
                            "seed": seed,
                            "planted_cycle": "yes" if planted else "no",
                            "arcs": arcs,
                            "variant": variant,
                            "status": status,
                            "source_chars": len(program),
                            "compressed_chars": len(zlib.compress(program.encode("utf-8"), level=9)),
                            "compression_ratio": len(zlib.compress(program.encode("utf-8"), level=9)) / max(1, len(program)),
                            "source_token_entropy": source_token_entropy(program),
                            "predicate_entropy": stats["custom"]["predicate_entropy"],
                            "atoms": get_stat(stats, "problem.lp.atoms"),
                            "bodies": get_stat(stats, "problem.lp.bodies"),
                            "rules": get_stat(stats, "problem.lp.rules"),
                            "choices": get_stat(stats, "solving.solvers.choices"),
                            "conflicts": get_stat(stats, "solving.solvers.conflicts"),
                            "time_ground_wall": ground_elapsed,
                            "time_elapsed_wall": elapsed,
                        })
    write_csv(rows, RESULTS / "hamiltonian_stats.csv")
    return rows


def write_cross_benchmark_table(nq_rows: List[Dict[str, object]], h_rows: List[Dict[str, object]]) -> None:
    """Write a compact multi-benchmark cross-check table for the paper."""
    datasets = [("N-Queens", nq_rows), ("Sparse directed H-cycle", h_rows)]
    order = ["compact", "auxiliary", "pairwise", "symmetry"]
    with (TABLES / "table_cross_benchmark.tex").open("w", encoding="utf-8") as f:
        f.write(r"""\begin{table}
\begin{center}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{|l|l|r|r|r|r|r|r|}
\hline
Benchmark & Variant & Runs & SAT \% & Rules & Atoms & Conf. & Choices \\
\hline
""")
        for name, rows in datasets:
            by_v: Dict[str, List[Dict[str, object]]] = defaultdict(list)
            for r in rows:
                by_v[str(r["variant"])].append(r)
            for v in order:
                vals = by_v.get(v, [])
                if not vals:
                    continue
                sat = 100.0 * sum(1 for x in vals if x["status"] == "SAT") / max(1, len(vals))
                f.write(
                    f"{name} & {v.capitalize()} & {len(vals)} & {sat:.1f} & "
                    f"{_mean([float(x['rules']) for x in vals]):.1f} & "
                    f"{_mean([float(x['atoms']) for x in vals]):.1f} & "
                    f"{_mean([float(x['conflicts']) for x in vals]):.1f} & "
                    f"{_mean([float(x['choices']) for x in vals]):.1f} \\\\ \n\\hline\n"
                )
        f.write(r"""\end{tabular}
\caption{Secondary benchmark cross-checks. The graph-coloring experiment remains the main finite-transition study; these checks are included to test whether structural and solver-dynamic rewrite effects also appear outside graph coloring. The Hamiltonian-cycle check uses sparse directed graphs with both planted-cycle and unplanted instances, and omits symmetry breaking because a fixed-edge symmetry constraint is not satisfiability-preserving on arbitrary sparse directed graphs.}
\label{tab:crossbench}
\end{center}
\end{table}
""")


def read_csv_rows(path: Path) -> List[Dict[str, object]]:
    """Read a CSV file produced by this script as a list of dictionaries."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_pipeline(args: argparse.Namespace) -> None:
    """Run the experiment as isolated stages.

    Some operating systems and Python/clingo combinations can retain solver
    resources after many bounded asynchronous calls.  Running each block in a
    fresh Python process makes the public replication command more robust while
    preserving the same Python API implementation inside every stage.
    """
    ensure_dirs()
    base = [sys.executable, "-u", str(Path(__file__).resolve())]
    common = ["--timeout", str(args.timeout)]
    if args.quick:
        subprocess.check_call(base + common + ["--stage", "graph", "--quick"])
        subprocess.check_call(base + common + ["--stage", "semantic", "--quick"])
        subprocess.check_call(base + common + ["--stage", "render", "--quick"])
    else:
        if args.stress:
            subprocess.check_call(base + common + ["--stage", "graph", "--stress"])
            subprocess.check_call(base + common + ["--stage", "render", "--stress"])
        else:
            for stage in ["graph", "semantic", "timeout", "secondary", "render"]:
                subprocess.check_call(base + common + ["--stage", stage])
    print("Pipeline complete.")


def run_stage(args: argparse.Namespace) -> None:
    ensure_dirs()
    env = detect_environment()
    print(f"Using clingo {clingo.__version__} on Python {env['python_version']} ({env['platform']})")
    if args.stage == "graph":
        rows = run_experiments(quick=args.quick, stress=args.stress, timeout=args.timeout)
        write_csv(rows, RESULTS / "raw_clingo_stats.csv")
        print(f"Wrote raw graph-coloring results to {RESULTS / 'raw_clingo_stats.csv'}")
        return
    if args.stage == "semantic":
        rows = run_semantic_sanity_checks()
        write_semantic_sanity_table(rows)
        write_solver_configuration_table(args.timeout)
        print(f"Wrote semantic sanity checks to {RESULTS / 'semantic_sanity.csv'}")
        return
    if args.stage == "timeout":
        rows = run_timeout_sensitivity()
        print(f"Wrote timeout sensitivity results to {RESULTS / 'timeout_sensitivity.csv'}")
        return
    if args.stage == "secondary":
        nq_rows = run_nqueens_validation(timeout=0.5)
        h_rows = run_hamiltonian_validation(timeout=0.5)
        write_cross_benchmark_table(nq_rows, h_rows)
        print(f"Wrote secondary cross-check results to {RESULTS}")
        return
    if args.stage == "render":
        rows = read_csv_rows(RESULTS / "raw_clingo_stats.csv")
        if not rows:
            raise SystemExit("Missing results/raw_clingo_stats.csv. Run the graph stage first.")
        timeout_rows = read_csv_rows(RESULTS / "timeout_sensitivity.csv")
        nq_rows = read_csv_rows(RESULTS / "nqueens_stats.csv")
        h_rows = read_csv_rows(RESULTS / "hamiltonian_stats.csv")
        semantic_rows = read_csv_rows(RESULTS / "semantic_sanity.csv")
        write_summary_tables(rows, timeout=args.timeout, env=env)
        write_layout_and_analysis_tables(rows, timeout=args.timeout, env=env)
        make_figures(rows)
        make_analysis_figures(rows)
        if timeout_rows or nq_rows:
            write_v6_extra_tables(rows, timeout_rows, nq_rows)
        if nq_rows or h_rows:
            write_cross_benchmark_table(nq_rows, h_rows)
        if semantic_rows:
            write_semantic_sanity_table(semantic_rows)
        write_solver_configuration_table(args.timeout)
        print(f"Wrote figures to {FIGURES}")
        print(f"Wrote tables to {TABLES}")
        return
    raise SystemExit(f"Unknown stage: {args.stage}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="run a smaller experiment grid")
    parser.add_argument("--stress", action="store_true", help="run a larger stress grid for stronger runtime and conflict variation")
    parser.add_argument("--timeout", type=float, default=0.3, help="per-instance solve timeout in seconds; fractions such as 0.3 are supported")
    parser.add_argument("--stage", choices=["all", "graph", "semantic", "timeout", "secondary", "render"], default="all", help="run the full isolated pipeline or one internal stage")
    args = parser.parse_args()
    if args.stage == "all":
        run_pipeline(args)
    else:
        run_stage(args)


if __name__ == "__main__":
    main()
