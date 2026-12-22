# Active Inference Skills for pymdp

Use this portable bundle to choose a procedure and record what its result supports.

| Skill | Observable output | Role |
| --- | --- | --- |
| [Check release and consumer compatibility](aii-check-release-compatibility/SKILL.md) | Compatibility matrix with observed scope | Task skill |
| [Compare inference results](aii-compare-inference/SKILL.md) | Comparison table with input identity and tolerances | Task skill |
| [Run a discrete perception model](aii-discrete-perception/SKILL.md) | Hand-calculated prior-times-likelihood update | Task skill |
| [Validate a GNN model](aii-validate-gnn/SKILL.md) | Strict parser and type-check diagnostics | Prerequisite |

## Choose a workflow

- [pymdp-gnn-roundtrip](https://github.com/ActiveInferenceInstitute/pymdp/blob/1c160ae37133c4002689d1334ff69696354995fd/docs-mkdocs/guides/gnn-interoperability.md) uses `local`. Catalogue status `pass`. Recorded run IDs `pymdp-gnn-publish`, `pymdp-gnn-belief-parity`.
- [repo-401134746](https://github.com/ActiveInferenceInstitute/pymdp/blob/1c160ae37133c4002689d1334ff69696354995fd/examples/README.md) uses `unspecified runtime`. Catalogue status `reference`. Documentary route.

The source links identify reviewed procedures. Check the runtime, input and revision listed by the route before using a retained check as evidence. Record a new observation separately.

## Install or refresh

Use the [pinned Active Inference Skills source](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/a51b4323f4aab07011948cb223203b9410a256e5) with Python 3.14 or 3.15. Set the source and destination to your checkouts. Review the dry run before installing in a project.

```sh
skills_source=/path/to/aii-active-inference-skills
project=/path/to/agent-project
test "$(git -C "$skills_source" rev-parse HEAD)" = "a51b4323f4aab07011948cb223203b9410a256e5" && \
PYTHONPATH="$skills_source/src" python3.14 -m aii_skills export \
  --target portable --out "$project" --repository ActiveInferenceInstitute/pymdp --dry-run
```

The portable target writes to `skills/`. For Codex use `--target codex`, and for Claude Code use `--target claude`. After reviewing the proposed paths and conflicts, repeat the command without `--dry-run` to install. To compare against this bundle, export the portable target to an empty staging directory.

The [selection receipt](repository-selection.json) records the host baseline, source revision, closure and route evidence. The [install manifest](.aii-skills-install.json) maps files to SHA-256 hashes. Each skill directory carries its own license. The [bundle notice](NOTICE) records attribution.
