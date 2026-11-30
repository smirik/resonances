# How the work is done

Working conventions agreed with the maintainer during the program, and the resource rules learned the hard way.

## An iteration

1. **Design, then measure.** A proposed rule (from a review, an outside specification, or a question page) is checked
   against the benchmark before it is implemented. Twice an outside specification was largely overturned by
   measurement (the free-omega gate v3 → v4; SPEC v2's four errors). Report which claims survived; a deviation is
   fine when the measurement behind it is stated.
2. **Physics, not counts.** Statuses are separated by physical criteria. An unavoidable convention becomes a setting
   (`AnalysisSettings` field + `.env.dist` key + `docs/config.md` line) whose comment says it is a convention and
   what it means physically.
3. **Literature with a skeptic.** Follow good literature, then let an independent reviewer (a second model or a
   context-free subagent, with access to the papers) try to break the argument. Ask the maintainer only where the skeptic
   disagrees.
4. **Independent tests.** Tests for a wave are written by a subagent without the implementer's context
   (`tests/resonances/independent_wN/`). When one fails, check the code first: on Oct 15, 6 of 9 failures were the
   code's fault. Disputes are recorded with their reason.
5. **Benchmark gate.** `make test-benchmark` must stay exact; every moved row is explained, and a change that moves an
   author row updates `KNOWN_DISAGREEMENTS.csv` with a reason. Diff the new run against the previous one row by row
   (summary.csv keyed by (example_id, resonance)) and explain every changed verdict.
6. **Independent review of the result.** Each wave ended with a review that tried to break it; its findings were
   verified one by one before fixing (several "fixes" in W17 corrected earlier claims of the implementer).
   For a new measurement that will decide a status, two blind implementations (W28 D9, e–i per episode): both read the
   same exported series and item list (`tmp/.../w28/audit-secular-zlk/data/`), Codex freezes and hashes its part
   before it reads the repository, and the comparison separates conventions (a coherence cut) from disagreements of
   sign or physics. A change to one's estimator after the comparison is recorded with its reason and old output.

## Resources

- Heavy runs: `nice -n 10`, at most 4 workers, no heavy test suites in parallel agents, never two pytest sessions in
  one working directory.
- Durable scratch in `tmp/<programme>/` (git-ignored), never only in a temporary directory.
- Freeze the code (a copy loaded through `PYTHONPATH`) before a paired comparison of runs.
- After the code changes, a simplification pass with a memory and CPU focus (the package must run on weak machines);
  verify it byte-identical on the benchmark (fingerprint every CSV row and figure before and after).
