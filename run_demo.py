from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import textwrap
from builtins import __dict__ as builtin_namespace
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent import HuggingFaceSLM, ModelSetupError, SkillAwareAgent, default_skills_root
from plugin import install_skill

DEMO_INSTALL_SPEC = "coding-problem-solver@demo_skill_repo"
REQUIRED_SECTIONS = (
    "### Problem Restatement",
    "### Inputs / Outputs / Constraints",
    "### Edge Cases",
    "### Algorithm",
    "### Complexity",
    "### Python Solution",
    "### Quick Verification",
)
PYTHON_BLOCK_PATTERN = re.compile(r"```python\s*(.*?)```", re.DOTALL | re.IGNORECASE)
SAFE_IMPORT_MODULES = {
    "bisect",
    "collections",
    "dataclasses",
    "functools",
    "heapq",
    "itertools",
    "math",
    "typing",
}
SAFE_BUILTIN_NAMES = {
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "float",
    "int",
    "len",
    "list",
    "max",
    "min",
    "pow",
    "range",
    "reversed",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
}
DISALLOWED_CALL_NAMES = {
    "__import__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
}
DISALLOWED_AST_NODES = (
    ast.AsyncFunctionDef,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.Global,
    ast.Lambda,
    ast.Nonlocal,
    ast.Raise,
    ast.Try,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
)


@dataclass(frozen=True)
class TestCase:
    args: tuple[Any, ...]
    expected: Any


@dataclass(frozen=True)
class CodingTask:
    name: str
    function_name: str
    prompt: str
    tests: tuple[TestCase, ...]


@dataclass(frozen=True)
class Evaluation:
    passed_tests: int
    total_tests: int
    section_hits: int
    complexity_mentioned: bool
    score: float
    error: str | None


class UnsafeCodeError(ValueError):
    """Raised when generated code falls outside the demo's safe subset."""


def build_tasks() -> list[CodingTask]:
    return [
        CodingTask(
            name="bounded-window-max-min",
            function_name="longest_stable_subarray",
            prompt=textwrap.dedent(
                """
                Solve this coding problem in Python.

                Write a function with this exact signature:
                def longest_stable_subarray(nums: list[int], k: int) -> int:

                Problem:
                Return the length of the longest contiguous subarray such that
                max(subarray) - min(subarray) <= k.

                Requirements:
                - Explain the algorithm clearly
                - Analyze time and space complexity
                - Handle edge cases
                - Put the code inside one ```python``` block

                Examples:
                - nums = [8, 2, 4, 7], k = 4 -> 2
                - nums = [10, 1, 2, 4, 7, 2], k = 5 -> 4
                """
            ).strip(),
            tests=(
                TestCase(args=([8, 2, 4, 7], 4), expected=2),
                TestCase(args=([10, 1, 2, 4, 7, 2], 5), expected=4),
                TestCase(args=([4, 4, 4], 0), expected=3),
                TestCase(args=([1], 3), expected=1),
            ),
        ),
        CodingTask(
            name="sum-of-subarray-minimums",
            function_name="sum_subarray_mins",
            prompt=textwrap.dedent(
                """
                Solve this coding problem in Python.

                Write a function with this exact signature:
                def sum_subarray_mins(nums: list[int]) -> int:

                Problem:
                Return the sum of the minimum value of every contiguous subarray.
                Because the answer can be large, return it modulo 1_000_000_007.

                Requirements:
                - Explain the algorithm clearly
                - Analyze time and space complexity
                - Handle duplicates correctly
                - Put the code inside one ```python``` block

                Examples:
                - nums = [3, 1, 2, 4] -> 17
                - nums = [11, 81, 94, 43, 3] -> 444
                """
            ).strip(),
            tests=(
                TestCase(args=([3, 1, 2, 4],), expected=17),
                TestCase(args=([11, 81, 94, 43, 3],), expected=444),
                TestCase(args=([1],), expected=1),
                TestCase(args=([2, 2],), expected=6),
            ),
        ),
    ]


def ensure_demo_skill_installed(*, force: bool = False) -> Path:
    install_root = default_skills_root()
    destination = install_root / "coding-problem-solver"
    if force or not destination.exists():
        install_skill(DEMO_INSTALL_SPEC, install_root=install_root, cwd=Path.cwd(), force=force)
    return destination


def extract_python_code(answer: str) -> str | None:
    match = PYTHON_BLOCK_PATTERN.search(answer)
    if match:
        return match.group(1).strip()
    generic_match = re.search(r"```(.*?)```", answer, re.DOTALL)
    return generic_match.group(1).strip() if generic_match else None


def _validate_import_name(module_name: str) -> None:
    root = module_name.split(".", 1)[0]
    if root not in SAFE_IMPORT_MODULES:
        allowed = ", ".join(sorted(SAFE_IMPORT_MODULES))
        raise UnsafeCodeError(f"Import '{module_name}' is not allowed. Allowed imports: {allowed}")


def validate_python_solution(code: str) -> ast.Module:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise UnsafeCodeError(f"Code does not parse: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, DISALLOWED_AST_NODES):
            raise UnsafeCodeError(f"Unsupported syntax in generated code: {type(node).__name__}")

        if isinstance(node, ast.Import):
            for alias in node.names:
                _validate_import_name(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise UnsafeCodeError("Relative imports are not allowed")
            _validate_import_name(node.module)
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            raise UnsafeCodeError("Dunder names are not allowed in generated code")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise UnsafeCodeError("Dunder attribute access is not allowed in generated code")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in DISALLOWED_CALL_NAMES:
                raise UnsafeCodeError(
                    f"Calling '{node.func.id}' is not allowed in generated code"
                )

    return tree


def _safe_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError("Relative imports are not allowed")
    _validate_import_name(name)
    return __import__(name, globals_dict, locals_dict, fromlist, level)


def _build_safe_builtins() -> dict[str, Any]:
    safe_builtins = {name: builtin_namespace[name] for name in SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _safe_import
    return safe_builtins


def _execute_code_inline(
    code: str,
    function_name: str,
    tests: list[dict[str, Any]],
) -> tuple[int, str | None]:
    namespace: dict[str, Any] = {"__builtins__": _build_safe_builtins()}
    try:
        tree = validate_python_solution(code)
        compiled = compile(tree, "<generated-solution>", "exec")
        exec(compiled, namespace, namespace)
        func = namespace.get(function_name)
        if not callable(func):
            return 0, f"Function '{function_name}' was not defined"
    except Exception as exc:
        return 0, f"Could not safely prepare generated code: {exc}"

    passed = 0
    for test_case in tests:
        try:
            result = func(*tuple(test_case["args"]))
        except Exception as exc:
            return passed, f"Runtime error while running {function_name}: {exc}"
        if result == test_case["expected"]:
            passed += 1
    return passed, None


def run_generated_function(
    code: str,
    function_name: str,
    tests: tuple[TestCase, ...],
    timeout_seconds: float = 3.0,
) -> tuple[int, str | None]:
    payload = {
        "code": code,
        "function_name": function_name,
        "tests": [
            {"args": list(test_case.args), "expected": test_case.expected} for test_case in tests
        ],
    }
    worker = textwrap.dedent(
        """
        import json
        import sys
        from run_demo import _execute_code_inline

        payload = json.load(sys.stdin)
        passed, error = _execute_code_inline(
            payload["code"],
            payload["function_name"],
            payload["tests"],
        )
        print(json.dumps({"passed": passed, "error": error}))
        """
    ).strip()

    try:
        completed = subprocess.run(
            [sys.executable, "-c", worker],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            cwd=Path(__file__).resolve().parent,
        )
    except subprocess.TimeoutExpired:
        return 0, "Generated code execution timed out"

    if completed.returncode != 0:
        stderr = completed.stderr.strip() or "worker process failed"
        return 0, f"Generated code worker failed: {stderr}"

    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return 0, f"Generated code worker returned invalid JSON: {exc}"
    return int(result["passed"]), result["error"]


def evaluate_answer(task: CodingTask, answer: str) -> Evaluation:
    section_hits = sum(section in answer for section in REQUIRED_SECTIONS)
    complexity_mentioned = "O(" in answer
    code = extract_python_code(answer)

    if not code:
        passed_tests = 0
        error = "No code block found"
    else:
        passed_tests, error = run_generated_function(code, task.function_name, task.tests)

    structure_score = 20 * (section_hits / len(REQUIRED_SECTIONS))
    correctness_score = 70 * (passed_tests / len(task.tests))
    complexity_score = 10 if complexity_mentioned else 0
    return Evaluation(
        passed_tests=passed_tests,
        total_tests=len(task.tests),
        section_hits=section_hits,
        complexity_mentioned=complexity_mentioned,
        score=round(structure_score + correctness_score + complexity_score, 1),
        error=error,
    )


def print_summary(label: str, results: list[tuple[CodingTask, Evaluation]]) -> None:
    total_score = round(sum(item.score for _, item in results), 1)
    total_passed = sum(item.passed_tests for _, item in results)
    total_tests = sum(item.total_tests for _, item in results)
    print("\n" + "=" * 88)
    print(label)
    print("=" * 88)
    print(f"Aggregate score: {total_score}")
    print(f"Unit tests passed: {total_passed}/{total_tests}")
    for task, evaluation in results:
        print(
            f"- {task.name}: score={evaluation.score}, "
            f"tests={evaluation.passed_tests}/{evaluation.total_tests}, "
            f"sections={evaluation.section_hits}/{len(REQUIRED_SECTIONS)}, "
            f"complexity={'yes' if evaluation.complexity_mentioned else 'no'}"
        )
        if evaluation.error:
            print(f"  note: {evaluation.error}")


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if not args.skip_install:
        ensure_demo_skill_installed(force=args.force_reinstall)

    tasks = build_tasks()[: args.limit]
    model = HuggingFaceSLM(
        model_name=args.model_name,
        use_4bit=not args.disable_4bit,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )
    agent = SkillAwareAgent(model, skills_root=args.install_root)

    baseline_results: list[tuple[CodingTask, Evaluation]] = []
    skill_results: list[tuple[CodingTask, Evaluation]] = []

    for task in tasks:
        baseline_answer = model.generate(
            system_prompt="You are a helpful assistant. Solve the task directly and completely.",
            user_prompt=task.prompt,
        )
        baseline_results.append((task, evaluate_answer(task, baseline_answer)))

        skill_answer = agent.answer(task.prompt, force_skill="coding-problem-solver")
        skill_results.append((task, evaluate_answer(task, skill_answer)))

        if args.show_answers:
            print("\n" + "#" * 88)
            print(f"TASK: {task.name} | BASELINE")
            print("#" * 88)
            print(baseline_answer)
            print("\n" + "#" * 88)
            print(f"TASK: {task.name} | WITH SKILL")
            print("#" * 88)
            print(skill_answer)

    print_summary("PLAIN BASELINE", baseline_results)
    print_summary("WITH CODING SKILL", skill_results)

    return {
        "baseline": [
            {"task": task.name, **asdict(evaluation)} for task, evaluation in baseline_results
        ],
        "skill": [
            {"task": task.name, **asdict(evaluation)} for task, evaluation in skill_results
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark a real Hugging Face small model with and without a coding skill."
    )
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Hugging Face model ID to load",
    )
    parser.add_argument(
        "--install-root",
        type=Path,
        default=default_skills_root(),
        help="Directory that stores installed skills",
    )
    parser.add_argument("--limit", type=int, default=2, help="Number of benchmark tasks to run")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=700,
        help="Maximum number of new tokens to generate per answer",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. Use 0 for greedy decoding.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used when sampling is enabled.",
    )
    parser.add_argument(
        "--disable-4bit",
        action="store_true",
        help="Disable 4-bit quantization and load the model in the chosen compute dtype",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip reinstalling the demo skill before the benchmark",
    )
    parser.add_argument(
        "--force-reinstall",
        action="store_true",
        help="Replace the installed demo skill before running the benchmark",
    )
    parser.add_argument(
        "--show-answers",
        action="store_true",
        help="Print the raw model answers for each task",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the benchmark summary as JSON in addition to the text report",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        summary = run_benchmark(args)
    except ModelSetupError as exc:
        print("Model setup error:")
        print(exc)
        raise SystemExit(1) from exc

    if args.json:
        print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
