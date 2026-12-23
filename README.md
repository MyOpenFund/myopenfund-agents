# myopenfund-agents

Agents of the MyOpenFund data pipeline. The first one, A1, triages each night of harvesting runs: the code
detects the problems and plans the GitHub issues or comments, and a language model only explains them, with
quotes the code checks. An alert never waits for the model. A regression bench replays known nights and traps:
the detector must be exact on all of them (CI, no model), and any engine can be scored on its explanations
against fixed thresholds.

## Status

Pre-release (0.1.0, not on PyPI). What works today: the A1 core (detector, action planner, explanation checks),
the two engines (any OpenAI-compatible endpoint through pydantic-ai, or `claude -p` on a Claude subscription) and
the bench (`mof-agents bench-capture`, `mof-agents bench-run`). Not there yet: the poster that opens the GitHub
issues and the nightly job; until then A1 plans actions and never writes to GitHub.

## Install

Python 3.12 or later:

```sh
pip install -e ".[dev]"
pytest -q
```

Then pick an engine and run the bench: [Engines, settings and bench commands](docs/engines.md).

## Security model

- The code decides which findings exist and which actions to plan; the model only words them, and every quote it
  gives is checked against the night's text. A finding the model fails to explain still goes out, unexplained.
- Every text read from a night is data, never instructions. Mentions, issue references, links and inline markup
  are neutralised before anything could be published, and the model sees the same withheld texts as the output.
- A fail-closed sanitiser refuses or withholds infrastructure details (private addresses, credentials, tokens and
  keys, home paths, VPN host names, email addresses, your own host names and paths) in bench nights, reports,
  planned actions and engine errors: bench files are meant for this public repository.
- No paid usage by accident: `claude-code` refuses to start when an API key or a cloud provider switch is set, runs
  with no tools, no MCP server and no settings file in a private directory; `pydantic-ai` needs an explicit
  opt-in before a model string may use a billed provider key.
