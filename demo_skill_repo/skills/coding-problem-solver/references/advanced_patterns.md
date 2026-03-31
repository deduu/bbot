# Advanced Patterns For Hard Coding Problems

## Monotonic Deque For Window Max And Min

Use this when a window needs fast access to its current maximum and minimum.

- Keep `max_q` in decreasing order of values.
- Keep `min_q` in increasing order of values.
- Push each new index after popping weaker candidates from the tail.
- If `nums[max_q[0]] - nums[min_q[0]]` violates the bound, advance the left pointer and discard expired indices from the front.
- This turns repeated max and min queries inside a sliding window into amortized `O(1)` work.

## Prefix Sums Plus Monotonic Deque

Use this when the problem asks for the shortest or best subarray satisfying a prefix-sum inequality, especially when negative numbers are allowed.

- Build `prefix[i] = sum(nums[:i])`.
- Maintain a deque of candidate prefix indices with increasing prefix values.
- While the current prefix makes the front candidate valid, update the answer and pop from the front.
- While the current prefix is smaller than the tail candidate, pop from the tail because the new prefix dominates it.

## Monotonic Stack For Contribution Counting

Use this when each element contributes to many subarrays as the nearest smaller or greater element.

- Compute how far each element extends to the left and right before a smaller or greater value blocks it.
- Break ties consistently. For subarray minimums, a common choice is:
  previous strictly smaller
  next smaller or equal
- The number of subarrays where `nums[i]` is the minimum is `left_count * right_count`.
- Multiply that contribution by `nums[i]` and sum across indices.

## Quick Sanity Check

Before finalizing, verify:

- the chosen inequality directions handle duplicates correctly
- indices are removed from deques or stacks at the right time
- the algorithm returns the example answers without special-casing them
