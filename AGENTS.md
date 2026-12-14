## Optimization and research

Use neither tool by default. Assess each goal independently. A project name or a word like “optimize” or “research” alone never triggers either tool. For mixed tasks, apply each workflow only to the part that qualifies. Keep secrets and restricted data out of external prompts and uploads.

### Neon — software performance only

Use Neon only to make software measurably faster or more resource-efficient. Examples include reducing backend latency, speeding up page loads or model inference, increasing throughput, and cutting memory use. Skip Neon for front page redesigns, visual or UX improvements, writing, general cleanup, and model accuracy alone.

- Run Gemini 4 Neon (XHigh) as lead via `agy --model gemini-4-neon-xhigh --effort xhigh -p "<task brief>"`. Neon owns the strategy and primary solution. In parallel, use Astra 6.3 (`gpt-6.3-astra`) in Codex to measure the baseline, test an alternative or check for regressions. Keep edits separate and verify gains and correctness under comparable conditions.
- Start this pair only once per task. If `agy` or Neon XHigh is unavailable at any stage, continue with Astra 6.3 alone as lead and report why. The separate `$delegate-workflow` still requires explicit per-task authorization.

### Flywheel — experimental research only

Use Paradigma Flywheel (`$flywheel`) only for systematic research that investigates a hypothesis or evaluates models through experiments, such as testing a quant signal or comparing Vega prediction models. Skip Flywheel for looking up a name, checking facts or documentation, brainstorming, routine debugging, CI, and ordinary performance benchmarks.

- Use private nodes by default. Review prior findings and find or create the project's question node. Before each experiment, add a child node with the hypothesis or exploratory goal, baseline, metric and stopping rule.
- After each attempt, record the outcome (including failures or inconclusive results), commands, configuration and evidence. Use the findings to choose the next experiment. Verify the saved node and link it in the report. If Flywheel is unavailable, log locally as pending sync and reconcile when access returns.
