from __future__ import annotations

import shutil
import unittest
from pathlib import Path

from agent import Skill, SkillRegistry
from plugin import install_skill
from run_demo import build_tasks, evaluate_answer


class SkillDemoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]
        self.temp_root = self.repo_root / "tests" / ".tmp"
        self.temp_root.mkdir(parents=True, exist_ok=True)

    def _fresh_install_root(self) -> Path:
        install_root = self.temp_root / "install_root"
        if install_root.exists():
            shutil.rmtree(install_root)
        return install_root

    def tearDown(self) -> None:
        install_root = self.temp_root / "install_root"
        if install_root.exists():
            shutil.rmtree(install_root)

    def test_demo_skill_is_valid(self) -> None:
        skill = Skill.from_directory(
            self.repo_root / "demo_skill_repo" / "skills" / "coding-problem-solver"
        )
        self.assertEqual(skill.name, "coding-problem-solver")
        self.assertTrue(skill.references)

    def test_plugin_installs_skill_from_repo_spec(self) -> None:
        install_root = self._fresh_install_root()

        destination = install_skill(
            "coding-problem-solver@demo_skill_repo",
            install_root=install_root,
            cwd=self.repo_root,
        )
        installed = Skill.from_directory(destination)
        self.assertEqual(installed.name, "coding-problem-solver")

    def test_registry_discovers_valid_installed_skill(self) -> None:
        install_root = self._fresh_install_root()
        install_skill(
            "coding-problem-solver@demo_skill_repo",
            install_root=install_root,
            cwd=self.repo_root,
        )
        registry = SkillRegistry(skills_root=install_root)
        self.assertIn("coding-problem-solver", registry.skills)

    def test_evaluator_accepts_correct_solution(self) -> None:
        task = build_tasks()[0]
        answer = """
### Problem Restatement
Find the longest window where max(nums[i:j]) - min(nums[i:j]) <= k.

### Inputs / Outputs / Constraints
- Input: a list of integers and an integer k
- Output: maximum valid window length
- Constraint: the answer should be near-linear

### Edge Cases
- empty movement after shrinking
- repeated values
- a single-element array

### Algorithm
Use two monotonic deques to maintain the current window maximum and minimum while moving a left pointer.

### Complexity
- Time: O(n)
- Space: O(n)

### Python Solution
```python
from collections import deque

def longest_stable_subarray(nums: list[int], k: int) -> int:
    max_q = deque()
    min_q = deque()
    left = 0
    best = 0

    for right, value in enumerate(nums):
        while max_q and nums[max_q[-1]] < value:
            max_q.pop()
        max_q.append(right)

        while min_q and nums[min_q[-1]] > value:
            min_q.pop()
        min_q.append(right)

        while nums[max_q[0]] - nums[min_q[0]] > k:
            if max_q[0] == left:
                max_q.popleft()
            if min_q[0] == left:
                min_q.popleft()
            left += 1

        best = max(best, right - left + 1)

    return best
```

### Quick Verification
- [8, 2, 4, 7], 4 -> 2
- [10, 1, 2, 4, 7, 2], 5 -> 4
""".strip()
        evaluation = evaluate_answer(task, answer)
        self.assertEqual(evaluation.passed_tests, evaluation.total_tests)
        self.assertGreaterEqual(evaluation.score, 90.0)

    def test_evaluator_rejects_unsafe_imports(self) -> None:
        task = build_tasks()[0]
        answer = """
### Problem Restatement
Test

### Inputs / Outputs / Constraints
Test

### Edge Cases
Test

### Algorithm
Test

### Complexity
- Time: O(1)

### Python Solution
```python
import os

def longest_stable_subarray(nums: list[int], k: int) -> int:
    return len(os.listdir("."))
```

### Quick Verification
Test
""".strip()
        evaluation = evaluate_answer(task, answer)
        self.assertEqual(evaluation.passed_tests, 0)
        self.assertIn("not allowed", evaluation.error or "")


if __name__ == "__main__":
    unittest.main()
