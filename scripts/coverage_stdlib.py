"""Stdlib-only line-coverage estimate for src/ocientai.

Runs every test file (tests/test_*.py, tests/unit/, tests/integration/)
in-process under sys.monitoring (Python 3.12+) or trace (fallback), then
reports executed / executable lines per module. Lines exercised only in
subprocesses (CLI/MCP integration tests) are not counted, so this is a
lower-bound estimate. For the full report: pip install coverage && make
coverage. Usage: PYTHONPATH=src python3 scripts/coverage_stdlib.py [--unit]
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "ocientai"
os.environ.setdefault("OA_LLM_PROVIDER", "mock")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


def executable_lines(path: Path) -> set[int]:
    code = compile(path.read_text(), str(path), "exec")
    lines, stack = set(), [code]
    while stack:
        current = stack.pop()
        for _start, _end, line in current.co_lines():
            if line is not None:
                lines.add(line)
        stack.extend(c for c in current.co_consts
                     if hasattr(c, "co_lines"))
    return lines


def test_files(only_unit=False):
    files = sorted((ROOT / "tests").glob("test_*.py"))
    files += sorted((ROOT / "tests" / "unit").glob("test_*.py"))
    if not only_unit:
        files += sorted((ROOT / "tests" / "integration").glob("test_*.py"))
    return files


def run_all(files, executed: set):
    failures = []
    for path in files:
        print(f"== {path.relative_to(ROOT)}", flush=True)
        # each file expects its own directory importable (helpers/siblings)
        sys.path.insert(0, str(path.parent))
        try:
            runpy.run_path(str(path), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (0, None):
                failures.append((path, f"SystemExit({exc.code})"))
        except BaseException as exc:  # noqa: BLE001 - report, keep going
            failures.append((path, repr(exc)))
        finally:
            sys.path.remove(str(path.parent))
    return failures


def main() -> int:
    only_unit = "--unit" in sys.argv
    executed: set[tuple[str, int]] = set()
    files = test_files(only_unit)

    if hasattr(sys, "monitoring"):
        monitoring = sys.monitoring
        tool_id = monitoring.PROFILER_ID
        src_prefix = str(SRC)

        def on_line(code, line_number):
            if code.co_filename.startswith(src_prefix):
                executed.add((code.co_filename, line_number))
            return None

        monitoring.use_tool_id(tool_id, "ocientai-coverage")
        monitoring.register_callback(tool_id, monitoring.events.LINE, on_line)
        monitoring.set_events(tool_id, monitoring.events.LINE)
        try:
            failures = run_all(files, executed)
        finally:
            monitoring.set_events(tool_id, 0)
            monitoring.free_tool_id(tool_id)
    else:  # Python < 3.12 fallback
        import trace
        tracer = trace.Trace(count=1, trace=0,
                             ignoredirs=[sys.prefix, sys.exec_prefix])
        failures = tracer.runfunc(run_all, files, executed)
        for (filename, line), _count in tracer.results().counts.items():
            if filename.startswith(str(SRC)):
                executed.add((filename, line))

    print("\n--- coverage estimate (stdlib, in-process lines only) ---")
    total_exec = total_lines = 0
    for path in sorted(SRC.rglob("*.py")):
        lines = executable_lines(path)
        if not lines:
            continue
        hit = {line for (name, line) in executed
               if Path(name) == path} & lines
        total_exec += len(hit)
        total_lines += len(lines)
        print(f"{path.relative_to(ROOT)}: {len(hit)}/{len(lines)} "
              f"= {100 * len(hit) / len(lines):.0f}%")
    pct = 100 * total_exec / total_lines if total_lines else 0
    print(f"TOTAL: {total_exec}/{total_lines} = {pct:.1f}%")
    if failures:
        print(f"\n{len(failures)} test file(s) FAILED:")
        for path, error in failures:
            print(f"  {path.relative_to(ROOT)}: {error}")
        return 1
    print(f"all {len(files)} test files passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
