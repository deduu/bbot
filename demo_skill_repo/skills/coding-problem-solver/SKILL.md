---
name: coding-problem-solver
description: Solve difficult coding and algorithm problems in Python. Use when the request asks for code, algorithm design, constraints analysis, edge-case handling, or complexity discussion, especially for sliding windows, monotonic deque or stack patterns, prefix sums, greedy methods, graphs, heaps, or dynamic programming.
---

# Coding Problem Solver

Follow this workflow in order.

1. Restate the task in one or two precise sentences.
2. Extract the inputs, outputs, and any hidden constraints from the examples.
3. List the edge cases before writing code.
4. Pick the simplest algorithm that meets the performance requirements.
5. State the time and space complexity explicitly.
6. Write the code.
7. Run a short visible verification against the examples and tricky cases.
8. If the verification exposes a flaw, fix the algorithm before finalizing.

## Output Contract

Return visible sections in exactly this order:

### Problem Restatement
### Inputs / Outputs / Constraints
### Edge Cases
### Algorithm
### Complexity
### Python Solution
### Quick Verification

## Pattern Loading Rules

Read [references/advanced_patterns.md](references/advanced_patterns.md) before answering when the task mentions any of these cues:

- longest or shortest subarray with a bound
- moving maximum or moving minimum
- absolute difference between max and min
- sum of subarray minimums or maximums
- nearest smaller or nearest greater element
- prefix sums with negative numbers

## Quality Bar

- Prefer Python unless the user asks for another language.
- Use clear variable names and straightforward control flow.
- Do not claim a brute-force solution is acceptable if a standard linear or near-linear pattern is expected.
- Call out invariants when a monotonic data structure is involved.
- Keep the explanation compact, but do not skip complexity or verification.
