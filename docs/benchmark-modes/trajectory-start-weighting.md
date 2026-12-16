---
sidebar-title: Trajectory Start Weighting
---

# Trajectory Start Weighting

`--trajectory-start-weighting` (CLI) or `trajectoryStartWeighting` (YAML, on the profiling phase) sets how the
lanes an `agentic_replay` run starts with draw their traces. It only changes the lanes that exist when the run
starts. A lane that finishes its trace later always takes the next trace from the dataset sampler and starts at
its first turn.

| Value | Each starting lane draws |
|---|---|
| `none` (default) | the next trace from the dataset sampler, whatever its length |
| `request-count` | a trace in proportion to its eligible start turns, with replacement |
| `output-tokens` | a trace in proportion to the recorded output tokens of its eligible start turns, with replacement |

The start turn inside the drawn trace is uniform in the start range (`--trajectory-start-min-ratio` /
`--trajectory-start-max-ratio`) with every value: the weighting only changes which trace a lane draws.

## Why the starting traces matter

A lane replays one trace after another. Over a long run every trace is replayed equally often, so a trace that
takes ten times as long to replay holds a lane for ten times as long. At any moment of a long run, the share of
lanes inside a given trace is `replay time of that trace / replay time of the dataset`.

With `none`, the starting lanes take one trace each from the sampler, whatever the traces' replay times. A trace
that takes one minute and a trace that takes two hours are equally likely to hold a starting lane. The run then
drifts towards the long-run mix as lanes finish and recycle, which takes about as long as the long traces take to
replay. Until then:

- fewer lanes are inside long traces, so the run sends fewer late turns, and late turns carry the longest prompts;
- more lanes are inside traces whose turns are quick, so the run sends more requests per minute, with shorter
  outputs.

A window measured near the start of a run therefore reads shorter inputs, shorter outputs and lower latencies than
the same window measured later.

A small example: half the traces have 10 turns and half have 90, and every turn takes as long. Over a long run 90%
of the lanes are inside 90-turn traces. A run that starts with `none` has half of them there.

`output-tokens` draws the starting traces the way a long run holds them: a trace is drawn in proportion to the
time it takes to replay, and the recorded output length of a turn stands for the time the turn takes. A trace with
more turns, or with turns that generate more, holds more of the starting lanes. Each lane then sends its own
trace's turns at that trace's pace.

`request-count` draws a trace in proportion to its eligible start turns, so every eligible start turn of the
dataset is equally likely. It treats every turn as taking as long: the starting lanes match a long run along trace
length, but traces whose turns generate more hold fewer of them than in a long run. It needs no recorded output
length.

Neither value changes anything else about the start of a run. Every starting lane sends its first request at the same
moment, from the request's first token, and the server begins with whatever caches and queues the warmup left it.

Use it when:

- the benchmark window is shorter than the replay time of a good share of the traces, and their replay times
  differ widely;
- the result is read as an absolute number (latency or capacity at a load level) and not only to compare two
  servers on the same replay.

## Eligible start turns and weights

- Traces without timestamps: the turns `k` a lane can prime at before profiling resumes at `k + 1`, inside the
  start range and capped at the second-to-last turn. A trace of `n` turns has `n - 1` of them over the full range;
  a single-turn trace has none and is never drawn. Turns that cannot open a session are left out.
- Timestamped traces: the recorded requests (root and subagents) inside the start window. The lane starts at one
  of them, drawn uniformly, instead of at a uniform instant of the window.

The weight of a trace is taken over the requests a starting lane can profile first: turn `k + 1` for each
eligible start turn `k`, or the recorded requests inside the start window. `request-count` counts them.
`output-tokens` sums their `max_tokens`, which trace loaders set from the recorded output length (for example
`output_length` of a Mooncake trace); the run fails at startup when a turn has none.

Use `output-tokens` with datasets that record the output length of every turn, and `request-count` otherwise. Some loaders fill `max_tokens` with
another value: the Exgentic loader uses the limit of the original request when there is one. The weight then follows
that limit, and when every turn has the same limit it is the same as weighting by the number of requests.

Output length is an estimate of replay time, not a measurement. It ignores the recorded delay between turns and the
time a request spends before its first token. It suits replays where generating the output takes most of a turn;
where the delays between turns dominate, `request-count` is the closer of the two.

## Requirements and notes

- The starting traces are drawn with replacement, so one trace can start on several lanes, each at its own start
  turn. This needs a cache-bust target (`--cache-bust`) or `--allow-dataset-wrap`, as wrapping does.
- The draws use their own random stream, derived from `--random-seed`, and do not advance the dataset sampler:
  recycled lanes take the sampler's traces from its first one. A recycled lane can therefore take a trace that is
  still running on a starting lane.
- The draws are deterministic in `--random-seed`.
- A single run still replays only the traces its lanes draw. Pool several runs with different `--random-seed`
  values when the dataset has few, very long traces.
- With `output-tokens`, the first request of each starting lane is longer than the dataset's average, because more lanes start on the
  traces that generate more. It is one request per lane.
- It applies to the whole run. In YAML, set it on the first profiling phase; a different value on any other phase is
  rejected.
- It does not apply to `--agentic-replay-lifecycle finite`, which starts every trace at its first turn.
- A run that uses it cannot have a `sessions: all` phase (one full pass): a trace drawn for several starting lanes
  would leave another trace without a session.

## Configuration

**CLI:** add `--trajectory-start-weighting output-tokens` (or `request-count`) to an `agentic_replay` run that sets a cache-bust target
(for example `--cache-bust system_suffix`) or `--allow-dataset-wrap`.

**YAML (profiling phase):**
```yaml
benchmark:
  phases:
  - name: profiling
    kind: profiling
    type: concurrency
    timingMode: agentic_replay
    trajectoryStartWeighting: output-tokens  # or request-count
```
