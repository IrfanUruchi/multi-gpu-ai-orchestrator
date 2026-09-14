# Auto-tuning and cache policy

## Context

The initial planner selected a workload distribution using available memory and synthetic benchmark results.

The model loaded successfully, but generation performance was poor:

* Initial configuration: 4.10 tokens/s
* Similar configuration: 3.52 tokens/s

The faster device was operating too close to its memory limit, leaving insufficient room for compute buffers and other runtime allocations.

The auto-tuner found a more effective distribution:

* Run 1: 32.109 tokens/s
* Run 2: 31.666 tokens/s
* Run 3: 31.797 tokens/s
* Median: 31.797 tokens/s

More aggressive configurations failed because the primary device ran out of memory while allocating compute or KV-cache buffers.

## Decision

Synthetic benchmarks will be used only to generate an initial configuration.

For supported runtimes, the final configuration should be selected through a short real-world auto-tuning run using the chosen model and launch settings.

Successful results will be cached and reused during later launches.

## Cache keys

Hardware benchmark results should be associated with:

* Stable device UUID
* Benchmark version
* Device architecture
* Relevant driver and runtime versions

Model auto-tuning results should be associated with:

* Model file fingerprint
* Ordered device UUIDs
* Runtime and image version
* Context size
* Parallel slot count
* Split mode
* Auto-tuner version

## Startup behavior

Restarting the orchestrator should not trigger benchmarking or auto-tuning when the cached configuration still matches the current system.

The following values should still be checked before every launch:

* Available device memory
* Device temperature and utilization
* Docker availability
* Runtime image availability
* Model file availability
* Port availability
* Existing container state

If the saved configuration no longer fits because another application is using memory, the launch should be blocked or adjusted without deleting the cached result.

## Re-running optimization

Auto-tuning should run again when:

* Hardware is added, removed, or replaced
* The model file changes
* The runtime image changes
* The context size or parallel slot count changes
* The split mode changes
* The auto-tuner version changes
* The user selects **Re-optimize**
