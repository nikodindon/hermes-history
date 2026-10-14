# Hermes History Analyzer

A tool to analyze Hermes Agent session history across all profiles, generating session summaries, global statistics, and a deep user profile analysis.

## Features

- **Session Summarization** - Reads all sessions from `~/.hermes/state.db` and profile directories
- **Global Statistics** - Aggregates tokens, costs, models, topics, projects across all sessions
- **User Profile Analysis** - Generates a detailed psychological/technical portrait including:
  - Technical identity & domains
  - Work patterns & habits
  - Problem-solving style
  - Experimentation level
  - Signature quirks & recurring pain points
  - Skill progression timeline
  - Collaboration & sharing style

## Installation

```bash
# Clone the repo
git clone https://github.com/nikodindon/hermes-history.git
cd hermes-history

# No additional dependencies - uses stdlib + Hermes's own environment
```

## Usage

### Quick Start (heuristic analysis, no LLM required)
```bash
python3 hermes_history_analyzer.py --user-profile --max-workers 4
```

### With LLM-enhanced summaries (uses Hermes's auxiliary client)
```bash
python3 hermes_history_analyzer.py --llm --user-profile --max-workers 2
```

### Options
| Flag | Description |
|------|-------------|
| `--hermes-home` | Hermes home directory (default: `/home/niko/.hermes`) |
| `--output-dir` | Output directory (default: `/home/niko/profile/hermeshistory`) |
| `--max-workers` | Parallel workers (default: 4) |
| `--llm` | Use Hermes's auxiliary client for LLM summaries |
| `--user-profile` | Generate deep user profile analysis |

## Output Files

| File | Description |
|------|-------------|
| `session_summaries.json` | Structured per-session summaries |
| `global_summary.json` | Aggregated statistics |
| `global_report.md` | Human-readable global report |
| `user_profile.json` | Structured user profile data |
| `user_profile_report.md` | **Deep user portrait (markdown)** |

## Requirements

- Python 3.8+
- Hermes Agent installed (for `--llm` mode)
- Access to `~/.hermes/state.db` and profile directories

## How It Works

1. **Fetches sessions** from the main SQLite database (`state.db`) and profile session directories
2. **Summarizes each session** using either:
   - Heuristic analysis (keyword matching on title/workspace)
   - LLM via Hermes's `call_llm` auxiliary client (cheap/fast tier)
3. **Aggregates globally** - tokens, costs, models, topics, workspaces, time patterns
4. **Builds user profile** - clusters sessions into projects, analyzes patterns, generates narrative

## Privacy

- **No data leaves your machine** - all analysis runs locally
- **Generated reports are gitignored** - `.gitignore` excludes all output files containing personal session data
- **Only the analyzer code is committed** - safe to push to public GitHub

## Example Output

The `user_profile_report.md` produces a detailed portrait like:

```markdown
# DEEP USER PROFILE — HERMES AGENT USER

## Executive Summary
This user is a highly technical, hands-on engineer who treats their local AI agent 
as a genuine development partner — not a chatbot...

## Technical Identity
**Primary domains:** Software Engineering, Linux System Administration, AI/ML & LLMs
**Technical depth:** Expert — kernel modules, Android internals, LLM inference internals
**Experimentation level:** Aggressive — 20+ models tested, hacks model loading
...

## Signature Quirks
- Starts sessions with French greetings ("salut", "coucou")
- Keeps OCR parasites in logs intentionally — values raw fidelity
- Tests obscure models that barely fit in RAM (15GB)
- Builds local-first: voicechat runs entirely on LAN (Tailscale)
...

## Recurring Pain Points
1. NVIDIA/CUDA resume failures
2. Android FLAG_SECURE blocking screen capture
3. NFS mount persistence across reboots
4. Model arch recognition for custom GGUF
```

## License

MIT - Feel free to use, modify, and distribute.