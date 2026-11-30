# Tests and fork maintenance

## Build the documentation

Run these commands from the fork's repository root. The build syncs curated
notebooks and runs MkDocs in strict mode with this checkout's configuration.

```bash
uv sync --extra docs
./gate.sh docs
```

Use the documented local serve workflow for previews. The JOSS manuscript has
its own Template render and provenance check.
[Local site workflow](../../docs-mkdocs/development/viewing-docs.md) · [Manuscript build](../manuscript/README.md)

## Validate changes

- [Test gates and notebook qualification](../../docs-mkdocs/development/testing.md)
- [GNN bridge validation against the pinned checkout](../../docs-mkdocs/guides/gnn-interoperability.md#validate-against-the-pinned-gnn-parser)
- [Measured commands and test counts](../../docs-mkdocs/development/gate-metrics.md)

## Maintain the fork

- [Contributor guide](../../CONTRIBUTING.md)
- [Fork boundaries and upstream sync](../../docs-mkdocs/guides/fork-and-upstream.md)
- [Fork-local sync and validation rules](../../AGENTS.md)
- [InstituteOS metadata and integration](../../.aii/README.md)
