# tests: agent guide

- Real data only. If a function is hard to test without a fake, split it into a pure function and a thin caller.
- Compute expected values independently of the code under test. A test that re-derives its expectation with the same function proves nothing.
- A count in an assertion needs a comment that derives it.
- Exhaustive checks state their scope: which signature, which carrier sizes.
- An `xfail` records a confirmed defect and must be `strict=True` with a one-line reason.
