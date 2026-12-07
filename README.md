# EDUC_BiDiM_IRM

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://aTrotier.github.io/EDUC_BiDiM_IRM.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://aTrotier.github.io/EDUC_BiDiM_IRM.jl/dev/)
[![Build Status](https://github.com/aTrotier/EDUC_BiDiM_IRM.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/aTrotier/EDUC_BiDiM_IRM.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/aTrotier/EDUC_BiDiM_IRM.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/aTrotier/EDUC_BiDiM_IRM.jl)


## How to update the website with this repository
### Write a course

An example is available in `src/template.jl`

### Pluto notebooks
Pluto notebooks are stored in the `examples` folder.

1. They should be converted into a html (the notebooks are not executed by the CI: the html files must be exported locally and committed)
```julia
using Pkg
Pkg.activate("docs")
using PlutoSliderServer
PlutoSliderServer.export_notebook("examples/pluto-X-Y-name.jl")   # one notebook → examples/pluto-X-Y-name.html
PlutoSliderServer.export_directory("examples/")                   # all the notebooks (slow)
```
and the `.html` and `.jl` files should be copied to `docs/src/public/pluto/`.

2. Each html should be included in a markdown page (see `docs/1-2-installation.md`)
````
```@raw html
<div style="height: 100vh; width: 100%; overflow: auto; border: 1px solid #ddd; border-radius: 8px;">
  <iframe src="./pluto-1-2-installation.html" style="width: 100%; height: 100%; border: 0;"></iframe>
</div>
```
````
3. the .md files should be added in the `make.jl`

### Exercise + solution from a single Pluto notebook

An exercise and its solution can be written in **one** source notebook, `examples/pluto-X-Y-name_src.jl` (see `examples/pluto-3-3-iterative_reconstruction_src.jl`). The script `src/split_notebooks.jl` generates the two notebooks:

```
examples/pluto-X-Y-name_src.jl  →  examples/pluto-X-Y-name.jl    (exercise)
                                   examples/pluto-X-Yb-name.jl   (solution)
```

1. In the source notebook, tag the **first line** of the cells that differ between the two versions:

| tag | cell kept in | state in the source notebook |
|:--|:--|:--|
| `# split: statement` | exercise only (e.g. `F1 = missing  # 👉`) | **disabled** (right-click menu of the cell → *Disable cell*) |
| `# split: solution` | solution only (completed code, folded answers) | enabled |
| `# split: statement,folded` / `# split: solution,folded` | same, for a cell whose code is hidden | |
| no tag | both | |

   The source notebook therefore runs the solution. Pluto forbids two cells defining the same variable: the exercise cell (`F1 = missing`) is disabled, the solution cell (`F1 = FFTOp(...)`) is enabled.

2. Generate (and export) the two notebooks, from the root of the repository:
```bash
julia --project=docs src/split_notebooks.jl examples/pluto-X-Y-name_src.jl            # exercise + solution (.jl)
julia --project=docs src/split_notebooks.jl examples/pluto-X-Y-name_src.jl --export   # + export to html (slow)
julia --project=docs src/split_notebooks.jl examples/pluto-X-Y-name_src.jl --publish  # + copy the .jl and .html to docs/src/public/pluto/
```
   The script checks the tags (first line, folding, exercise cells disabled) and stops with an error otherwise.

3. Only edit the `_src.jl` notebook: the exercise and solution notebooks are overwritten each time the script is run.

4. The exercise and the solution can be displayed on the same page (see `docs/src/4-2-mse_homework.md`): the exercise iframe, then a `## Solution` section with the solution iframe.

`src/split_notebooks.jl` is adapted from [PlutoSplitter.jl](https://github.com/jusack/PlutoSplitter.jl) (MIT license) for Pluto 1.x.

### Jupyter notebooks
Jupyter notebooks (`.ipynb`) are also stored in the `examples` folder (use a name without spaces).

1. Export them into html (written to `docs/src/public/jupyter`):
```bash
docs/export_jupyter.sh                              # all the notebooks of examples/
docs/export_jupyter.sh examples/my_notebook.ipynb   # only one notebook
docs/export_jupyter.sh --execute ...                # re-run the notebook before the export
```
The script uses `uvx` (from [uv](https://docs.astral.sh/uv/)) to run `nbconvert` in a temporary environment. Without `--execute`, the outputs saved in the notebook are exported: run and save the notebook first.

2. Each html should be included in a markdown page, with a link to open the notebook in Google Colab (see `docs/src/4-2-hands_on_bruker_pulseq.md`):
````
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CRMSB/EDUC_BiDiM_IRM/blob/main/examples/my_notebook.ipynb)

```@raw html
<div style="height: 100vh; width: 100%; overflow: auto; border: 1px solid #ddd; border-radius: 8px;">
  <iframe src="./jupyter/my_notebook.html" style="width: 100%; height: 100%; border: 0;"></iframe>
</div>
```
````
3. the .md files should be added in the `make.jl`

## Check the results

```julia
using LiveServer
servedocs(; buildfoldername="build/1")
```


