# SMAT: Self-Modeling Agent Teams

SMAT gives an agent team a persistent model of its members' capabilities, confidence reliability and verification needs. The team updates this state from verified task outcomes and uses it to guide subsequent routing and arbitration.

Companion code for *Decision-level information fusion through persistent team-level self-models in multi-agent large language model systems*.

## What is included

- **Core library:** persistent self-models, task routing, verification, arbitration, answer scoring and callable experiment conditions.
- **Model interfaces:** asynchronous vLLM, OpenAI and Anthropic backends, with planner, executor and reviewer prompts.
- **Protocol references:** SMAT-R acquisition selection, weighted PAV calibration, confidence-window filtering and validity masks.
- **Reusable team skill:** a standalone CLI that adds persistent routing state to an existing agent or subagent workflow.
- **Configuration and tests:** historical settings, a model-serving helper and offline checks.

## Install

Use Python 3.10 or later:

```console
python -m pip install -e ".[dev]"
python -m pytest tests -q
```

Optional dependencies: `.[data]` for the benchmark preparation helper and `.[anthropic]` for the Anthropic backend.

## Use SMAT with your agent team

The standalone skill CLI requires only the Python standard library:

```console
python skills/smat-vibecoding/smat_team.py init --agents planner,executor,reviewer --categories coding,debugging,research,writing,review
python skills/smat-vibecoding/smat_team.py dispatch --category coding
python skills/smat-vibecoding/smat_team.py record --agent executor --category coding --confidence 4 --outcome success
python skills/smat-vibecoding/smat_team.py status
```

Record success only after verifying the outcome. State is stored locally in `.smat/state.json` and refreshed every five recorded tasks. See the [skill instructions](skills/smat-vibecoding/SKILL.md) for the complete workflow.

## Use the experiment library

With a separately running compatible model server, pass a task list to the asynchronous API:

```python
from smat import DEFAULT_AGENT_PROMPTS, VLLMBackend, run_condition

backend = VLLMBackend(
    model="meta-llama/Llama-3.3-70B-Instruct",
    base_url="http://localhost:8000",
    seed=1,
)

# Inside an async function; tasks is your locally prepared task list.
outcomes = await run_condition(
    "Full_SMAT", backend, DEFAULT_AGENT_PROMPTS, "MATH-500", tasks
)
```

`run_condition` processes tasks in their supplied order and starts with fresh state. `configs/default.yaml` records historical settings; it is not loaded automatically by this API. See [data preparation](data/README.md) for the expected task fields.

## Code organization

| Location | Purpose |
|---|---|
| `src/smat/self_model.py`, `arbitration.py` | Team state, dispatch and arbitration |
| `src/smat/conditions.py`, `hedge.py` | Experiment conditions and the historical Hedge control |
| `src/smat/llm_backend.py`, `prompts.py` | Model clients and role prompts |
| `src/smat/extraction.py`, `taxonomy.py` | Answer extraction, scoring and task categories |
| `src/smat/revision_protocol.py` | Selected SMAT-R protocol reference functions |
| `skills/smat-vibecoding/` | Reusable team skill |

The executable library follows the historical SMAT implementation at commit `fcc5204952f782e27365077d8811f2823e743a53`; its `Hedge` control is category-blind. The SMAT-R reference functions are separate from that execution path and do not constitute the complete revised experiment implementation.

This code deposit includes the implementation and usage materials. Results and supporting tables accompany the manuscript; benchmark files and model outputs are kept outside the current code working tree.

## License

See [LICENSE](LICENSE).
