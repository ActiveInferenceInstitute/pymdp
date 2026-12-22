# pymdp documentation

Use this hub for the Active Inference Institute fork. The local MkDocs build
reads `docs-mkdocs/` and includes fork additions such as the GNN bridge guide.
The public Read the Docs site follows upstream `infer-actively/pymdp`.
[Local site index](../docs-mkdocs/index.md) · [Published upstream site](https://pymdp-rtd.readthedocs.io/en/latest/)

- Set up an environment, try an agent, or export your model. [Guides](guides/README.md)
- Look up model conventions, the Python API, or releases. [Reference](reference/README.md)
- Run validation, build the documentation, or update the fork. [Development](development/README.md)
- Render and verify the JOSS source edition. [Manuscript](manuscript/README.md)

## Which behavior belongs to the published software description?

The [publication note](manuscript/00_publication_note.md) dates the JOSS
description. Its [usage section](manuscript/04_usage.md) explains how to
combine methods of an `Agent` into a custom `step()`. Before reproducing an
example, record the installed version and whether the implementation uses
the JAX API or the legacy NumPy interface. Check method signatures against
that version.
