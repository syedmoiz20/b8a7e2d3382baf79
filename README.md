# NEON Agent Solver

A Python agent for the Neon Health websocket puzzle. It connects to the NEON challenge channel, reconstructs timestamped prompts, and responds to the authentication checkpoints automatically.

## What It Handles

- Intro frequency selection
- Vessel authorization code submission
- Resume-based prompts for education, work experience, skills, best project, and mission fit
- Math checkpoints with `Math.floor(...)` expressions
- Wikipedia summary word lookups
- Final transmission verification by recalling a word from an earlier response

## Files

- `open-comms.py`: the solver
- `session.jsonl`: optional transcript log produced during runs

## Requirements

- Python 3
- `requests`
- `websocket-client`

## Usage

```bash
python3 open-comms.py --debug
```

Optional overrides:

```bash
python3 open-comms.py \
  --education-summary-text "BS in Computer Science and Cognitive Science from the University of Michigan." \
  --work-summary-text "Software engineer with ML, distributed systems, cloud, and full-stack experience at GigaBrain, Vouched, Amazon, and Capital One." \
  --best-project-text "Best project: GigaBrain Ultra, a Reddit-scale social listening system using Vertex AI embeddings and Cloud Spanner vector search to deliver low-latency marketer insights."
```

The script writes prompt/response logs to `session.jsonl` by default.
