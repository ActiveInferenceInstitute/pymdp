# pymdp: A Python library for active inference in discrete state spaces

This source edition renders the full upstream JOSS manuscript using Template. It preserves `paper/paper.md` and `paper/paper.bib` for upstream compatibility.

The [published 2022 paper](https://doi.org/10.21105/joss.04098) describes the software at publication. The [current library documentation](../../docs-mkdocs/index.md) describes the JAX implementation and migration paths.

The numbered Markdown sections assemble in filename order. `config.yaml` defines
publication metadata and PDF output. `preamble.md` supplies LaTeX configuration,
and `references.bib` supplies machine-readable citations.

## Render and verify

From the root of a clean source checkout, with Git, uv, Pandoc, XeLaTeX, BibTeX,
and the [Template LaTeX dependencies](https://github.com/docxology/template/blob/87704feae0a4490ef7dad9c931d268e8c30273c2/docs/guides/startup-and-setup.md):

```bash
source_checkout="$(pwd -P)"
slug="$(basename "$source_checkout")"
renderer_checkout="$(mktemp -d)/template"
git init -q "$renderer_checkout"
git -C "$renderer_checkout" remote add origin https://github.com/docxology/template.git
git -C "$renderer_checkout" fetch --depth=1 --filter=blob:none origin 87704feae0a4490ef7dad9c931d268e8c30273c2
git -C "$renderer_checkout" sparse-checkout set docs infrastructure scripts
git -C "$renderer_checkout" checkout --detach FETCH_HEAD
cd "$renderer_checkout"
uv sync --locked --no-dev
mkdir -p projects/working
ln -s "$source_checkout" "projects/working/$slug"
uv run --no-sync python scripts/pipeline/stage_03_render.py --project "working/$slug"
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project "working/$slug"
```

Read the assembled PDF at `output/pdf/${slug}_combined.pdf` in the source checkout.
Its validation report and source-bound provenance receipt are in `output/reports/`.
The build writes generated artifacts under `output/`. Use a disposable source
checkout if the project is already using that directory for other output.

## Reading the front matter

The fork adds two illustrations ahead of the [publication note](00_publication_note.md).
The paper's original seven authors, historical text and references remain unchanged.
The title page and abstract use the LaTeX hooks in [preamble.md](preamble.md).
The byline there follows the author list in [config.yaml](config.yaml), including
the single ORCID link supplied by [the upstream source](../../paper/paper.md).
The diagrams explain the model in the [summary](02_summary.md) and
[introduction](03_introduction.md). They do not report a result from the 2022 paper.

The [cover](art/cover.svg) on page 1 follows a control from the agent to the
environment and the next observation back to the agent. The
[graphical abstract](art/graphical-abstract.svg) on page 2 works through one
hypothetical step with two hidden states.

1. Start with equal probability on A and B. A binary sensor signals with
   probability 0.80 in A and 0.20 in B. Draws are independent given the states.
2. A signal gives joint masses of 0.40 for A and 0.10 for B. Normalizing gives
   posterior probabilities of 0.80 and 0.20.
3. A deterministic hold preserves those weights. A deterministic swap exchanges
   them. Under the same sensor model, a second signal then has probability
   `0.80 × 0.80 + 0.20 × 0.20 = 0.68` or `0.20 × 0.80 + 0.80 × 0.20 = 0.32`,
   respectively. These are predictions conditioned on actions. Ranking actions
   would require specifying an objective.

The editable SVG drawings contain titles and text descriptions. The renderer
reads their checked-in PNG exports. After editing a drawing, reproduce both
exports from the repository root using librsvg and Arial.

```sh
for figure in cover graphical-abstract; do
  rsvg-convert -z 2 -o "docs/manuscript/art/$figure.png" "docs/manuscript/art/$figure.svg"
done
```
