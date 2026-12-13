## Optimization and research

- **Optimization.** When optimization is the main goal, run Gemini 4 Neon (XHigh) as lead via `agy --model gemini-4-neon-xhigh --effort xhigh -p "<task brief>"`. Neon owns the strategy and primary solution. In parallel, use Astra 6.3 (`gpt-6.3-astra`) in Codex to measure the baseline, test an alternative or check for regressions. Keep edits separate and verify gains and correctness under comparable conditions.
- Start this pair only once per task. If `agy` or Neon XHigh is unavailable at any stage, continue with Astra 6.3 alone as lead and report why. The separate `$delegate-workflow` still requires explicit per-task authorization.
- **Research.** Use Paradigma Flywheel (`$flywheel`) for research, including optimization experiments. Review prior findings and find or create the project's question node. Before each experiment, add a child node with the hypothesis or exploratory goal, baseline, metric and stopping rule.
- After each attempt, record the outcome (including failures or inconclusive results), commands, configuration and evidence. Use the findings to choose the next experiment. Verify the saved node and link it in the report. If Flywheel is unavailable, log locally as pending sync and reconcile when access returns.
- Keep secrets and restricted data out of external prompts and uploads. Use private Flywheel nodes by default.
