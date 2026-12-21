# Experiment contract

An InferProof experiment is a claim about inference-time acceleration. It is not
a configuration dump and not a single benchmark number.

## Required fields

Every experiment records:

- model, revision, dtype, and device;
- backend and backend version;
- exact workload file and seed;
- request concurrency and output-length policy;
- correctness reference;
- raw result file paths;
- exact reproduction command;
- before and after metrics;
- the condition under which the change should be reverted.

## Correctness

Throughput is comparable only when all requests generate the intended number of
tokens and the output remains acceptable.

For deterministic comparisons:

- use greedy decoding;
- fix the model revision and tokenizer;
- disable EOS or otherwise enforce the requested output length;
- compare token ids or a documented semantic check.

If correctness cannot be checked automatically, the experiment is exploratory
and cannot be called an improvement.

Use `inferproof compare` to compare exact output token ids. A performance delta
is reportable only when the comparison exits successfully and
`correctness.passed` is true.

## Reporting

Metrics are reported at three levels:

1. per request: TTFT, TPOT, end-to-end latency, output tokens;
2. run summary: p50/p95 latency, wall time, output-token throughput;
3. hardware: memory, utilization, and power only when measurement is available.

Aggregate throughput is generated output tokens divided by wall-clock run time.
It is not the sum of per-request tokens per second.

