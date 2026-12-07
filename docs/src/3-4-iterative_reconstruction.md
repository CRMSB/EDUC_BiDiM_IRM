# Practical — iterative reconstruction with linear operators

Build the encoding operator ``E = P\,F\,S`` of a parallel imaging acquisition step by step (first by hand with `LinearOperator`, then with the operators of MRIReco.jl), reconstruct the image with a conjugate gradient, and extend it to a radial (non-Cartesian) acquisition.

1. Click on **Edit or run this notebook** (top right of the notebook below) and download the notebook file (`.jl`).
2. The notebook needs the dataset `kspace_brain_8ch.mat` (the same as in the previous practicals), in a folder `ressources/data/` next to the folder of the notebook, or change `data_path` in the notebook.
3. Open it with Pluto on your computer (see [Installation](1-2-installation.md)). The first execution takes several minutes.
4. Complete the cells marked 👉: an automatic check after each step tells you if your operator is correct. If you are stuck, unfold the **Solution** block below the cell.
5. The completed notebook, with all the figures, is at the bottom of this page.

```@raw html
<div style="height: 100vh; width: 100%; overflow: auto; border: 1px solid #ddd; border-radius: 8px;">
  <iframe src="./pluto/pluto-3-4-iterative_reconstruction.html" style="width: 100%; height: 100%; border: 0;"></iframe>
</div>
```

## Solution

```@raw html
<div style="height: 100vh; width: 100%; overflow: auto; border: 1px solid #ddd; border-radius: 8px;">
  <iframe src="./pluto/pluto-3-4b-iterative_reconstruction.html" style="width: 100%; height: 100%; border: 0;"></iframe>
</div>
```
