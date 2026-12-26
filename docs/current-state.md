# Current state and next session

## Objective

Build a distilled local specialist with high task quality and very low complete-response latency. The question type is flexible. Select the task through data, evaluation and browser feasibility evidence. SQL, educational hints, extraction and context-grounded answers are candidates.

The current targets are ≥90% task success on primary and challenge sets, primary success within 3 percentage points of the teacher, warm median ≤2 seconds and p95 ≤3 seconds on the reference device. These are unmeasured requirements. [Specification](specs/distilled-local-specialist.md) · [Checklist](mvp-checklist.md) · [Resources](mvp-resources.md)

## What exists

- The specification, checklist, resource record and experiment plan describe teacher sequence distillation, response-only SFT, error-focused augmentation, optional GRPO, 4-bit export and browser optimization.
- SQL development probes passed native DuckDB, Chromium DuckDB-WASM parity and outer-host isolation checks. [Raw evidence](sql-slm-mvp-smoke.json)
- No trained specialist, task selection result, teacher quality score or browser model latency measurement exists.
- Earlier business research has been condensed into [project history](../HISTORY.md). Removed detailed files remain in Git history at 1729852.

## API latency is an open question

No measurement has established that calling a suitable API is too slow for this workload. The Pathion example is a user-supplied reference, with its source figures unverified. Local inference may be faster or slower depending on model, output length, context, runtime and hardware.

Measure a representative hosted baseline before claiming a latency advantage. Record first-token and complete-answer time, median, p95, token usage, quality, provider settings, connection conditions and errors. A single connectivity test cannot establish workload latency or p95. Previous training-time and accuracy estimates in conversation were planning guesses, not benchmarks.

## Alibaba API test remains blocked

The user configured a secret named DASHSCOPE_API_KEY through environment settings. The last inspected running instance still reported no secret bindings, and the variable was absent. Connections to dashscope-intl.aliyuncs.com failed at the Cloud proxy with HTTP 403 before reaching the API.

A newer environment configuration was published, while this running instance retained its earlier source version. Attempts to request Alibaba hostname access for the current instance were rejected with “The published configuration does not allow this network access.” A published version alone does not establish that its secret binding or network access is ready in this chat.

No authenticated model call was made. Authentication, model availability, quality and API response latency remain untested. The API key value was not supplied in chat or stored in this repository. A DIRECT rule in the user's local routing app does not change Cloud egress policy.

## Resume from here

1. Use the updated environment in a new chat, or apply its settings to the current instance when supported. Recheck actual readiness rather than assuming publication updated a running machine.
2. Confirm DASHSCOPE_API_KEY is available without printing its value. Confirm authorized egress to the endpoint matching the key's product. The standard international endpoint is https://dashscope-intl.aliyuncs.com/compatible-mode/v1. Coding Plan uses a separate product endpoint, https://token-plan.ap-southeast-1.maas.aliyuncs.com. Do not send the key to unrelated destinations.
3. Make one small authorized request with a model supported by that endpoint. Record sanitized status, model and elapsed time. Keep credentials out of output, files and Git.
4. Establish a small explicit call and spend budget before a repeated latency and quality benchmark. Use representative questions and fixed settings, then compare the hosted baseline with local candidates at comparable quality.
5. Continue task selection and distillation using measured results. Keep targets and observed outcomes separate.
