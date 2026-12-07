### A Pluto.jl notebook ###
# v1.0.3

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 2f1bc155-258d-46a5-ba05-42d1aa5d450e
ChooseDisplayMode()

# ╔═╡ 2d7004e9-0037-4a1e-96d4-b57d9c626856
html"""
	<h1 style="text-align:center">
		Graduate Program - Biomedical MRI
	</h1>
	<div style="text-align:center">
		<p style="font-weight:bold; font-size: 35px; font-variant: small-caps; margin: 0px">
			Lesson 3-4: Iterative reconstruction with linear operators
		</p>
		<p style="font-size: 30px; font-variant: small-caps; margin: 0px">
			Aurélien Trotier
		</p>
		<p style="font-size: 20px;">
			CRMSB - Université de Bordeaux / CNRS
		</p>
	</div>
"""

# ╔═╡ 17062998-a6db-4fc4-a07e-a605c909634d
begin
	# Layout
	using PlutoUI
	using PlutoUI: Slider   # CairoMakie also exports a `Slider`
	using PlutoTeachingTools
	using HypertextLiteral

	# Plot (CairoMakie : no OpenGL needed)
	using CairoMakie

	# Data and reconstruction
	using MAT
	using FFTW
	using MRIReco          # linear operators : LinearOperator, FFTOp, SensitivityOp, SamplingOp, DiagOp, NFFTOp...
	using LinearAlgebra
	using Random

	PlutoUI.TableOfContents()
end

# ╔═╡ 2eb3082a-7021-46d6-b22f-98edbd2f94b4
md"""
!!! info "How to use this notebook"
    * You build the **encoding operator** ``E`` of a parallel imaging acquisition step by step: first **by hand** with `LinearOperator`, then with the operators of **MRIReco.jl**.
    * Complete the cells marked 👉 (replace `missing`). After each step, a **check** tells you if your operator does the right thing.
    * If you are stuck, unfold the **Solution** block below the cell. The answers to the questions are also given in folded blocks: try first!
    * Section 7 gives you a **conjugate gradient** solver: you pass it your operator and the data, and compare your reconstruction with the reference. Section 8 does the same for a **radial** (non-Cartesian) acquisition.
    * Prerequisites: lessons 3-1 (basic reconstruction: FFT, undersampling) and 3-2 (parallel imaging: SENSE).
"""

# ╔═╡ 450df96b-eaea-46e9-946e-8098fd0117e8
md"""
# 1. Introduction

## 1.1 The acquisition as a linear model

In lesson 3-2, the SENSE reconstruction unfolded the aliased pixels one by one. A more general approach writes **the whole acquisition** as a linear model:

```math
\mathbf{y} = E\,\mathbf{x} + \mathbf{n}, \qquad E = P\,F\,S
```

| symbol | what it does | size (input → output) |
|:--|:--|:--|
| ``\mathbf{x}`` | the image we want (vectorized) | ``N = N_x N_y`` |
| ``S`` | multiplies the image by the sensitivity ``C_l`` of each coil | ``N \to N\,N_c`` |
| ``F`` | 2D Fourier transform of each coil image | ``N\,N_c \to N\,N_c`` |
| ``P`` | keeps only the acquired k-space samples (sampling mask) | ``N\,N_c \to M`` |
| ``\mathbf{y}`` | the ``M`` acquired samples (raw data), ``\mathbf{n}`` the noise | ``M`` |

The reconstruction then consists in finding the image ``\mathbf{x}`` that best explains the data: this only requires to apply ``E`` and its **adjoint** ``E^H`` (section 7), for **any** sampling pattern — even non-Cartesian (section 8).

## 1.2 What you will build

The figure shows the intermediate results of ``E`` applied to the reference image, for the sampling mask chosen in section 2.1. Your goal is to build the operators that reproduce it (section 6.5).
"""

# ╔═╡ 33cbae7e-b04f-428d-a589-dd7d700bb3c1
pipeline_figure(img, maps_8ch .* img, fft2c(maps_8ch .* img) ./ sqrt(Npix),
	fft2c(maps_8ch .* img) ./ sqrt(Npix) .* mask; title="Reference: E x = P F S x (computed without operators)")

# ╔═╡ e92b74bd-dc07-492e-88b8-6fae3ea85923
md"""
!!! note "Why operators and not matrices?"
    ``E`` is a matrix of size ``M \times N``: for this dataset (``N`` ≈ 35 000 pixels, 8 coils), it has billions of complex entries (tens of GB). We never build it. An **operator** is an object that behaves like a matrix (`size`, product `*`, adjoint `'`, composition) but only stores **how** to compute ``E\mathbf{x}`` and ``E^H\mathbf{y}`` (an FFT, a multiplication by the maps, a selection of samples). MRIReco.jl, BART, Gadgetron... all work this way.
"""

# ╔═╡ 566de4b5-4f95-41cd-b4d1-f0db5e7749ff
md"""
# 2. The data

The file contains `kspace_8ch` (fully sampled k-space of each coil, ``N_x \times N_y \times N_c``) and `map_8ch` (the sensitivity maps).

!!! warning "Path to the data"
    The file `kspace_brain_8ch.mat` is expected in `ressources/data/`. Change `data_path` below if you stored it somewhere else.
"""

# ╔═╡ 45a1c612-b96e-4b7d-86e3-bd3e0af8a568
data_path = joinpath(@__DIR__, "..", "ressources", "data", "kspace_brain_8ch.mat")

# ╔═╡ 1d658eee-a4be-45c7-841a-e65360e4b7a3
begin
	vars = matread(data_path)
	kspace_8ch = vars["kspace_8ch"]       # Nx × Ny × Nc
	maps_8ch = vars["map_8ch"]            # Nx × Ny × Nc
	Nx, Ny, Nc = size(kspace_8ch)
	Npix = Nx * Ny

	img_8ch = ifft2c(kspace_8ch)          # coil images
	# reference image : sensitivity-weighted coil combination
	img = sum(conj.(maps_8ch) .* img_8ch, dims=3)[:, :, 1] ./ (sum(abs2.(maps_8ch), dims=3)[:, :, 1] .+ eps())
	x_ref = vec(img)                      # the image as a vector : the input of the operators
end;

# ╔═╡ 85b1cdac-a14a-48df-a98b-bdcf9543fc82
md"""
Image size: ``N_x \times N_y`` = $(Nx) × $(Ny) = $(Npix) pixels, ``N_c`` = $(Nc) coils.

Coil : $(@bind coil Slider(1:Nc, default=1, show_value=true))
"""

# ╔═╡ 6288007e-2b45-4a25-bb9a-40a2e0f03de7
let
	f = Figure(size=(1100, 330))
	panel!(f[1, 1], abs.(img); title="reference image |x|")
	panel!(f[1, 2], abs.(img_8ch[:, :, coil]); title="coil $(coil) image (measured)")
	panel!(f[1, 3], abs.(maps_8ch[:, :, coil]); title="sensitivity |C$(coil)|", colormap=:viridis)
	panel!(f[1, 4], log10.(abs.(kspace_8ch[:, :, coil]) .+ 1e-3); title="coil $(coil) k-space (log)", colormap=:inferno)
	f
end

# ╔═╡ c08a6d31-ca77-4cb1-93fe-26d6e47e15eb
md"""
## 2.1 The sampling mask

The same mask is used for all the coils. Start with ``R = 2``; you will change the mask and ``R`` in section 7 (all the sections are updated):

Sampling mask : $(@bind mask_choice Select(["regular" => "regular lines + 16 ACS lines", "random" => "random lines + 16 central lines", "poisson" => "Poisson disc + center (2D)"]))

Acceleration ``R`` : $(@bind R_acc Select([2, 3, 4, 6], default=2))
"""

# ╔═╡ 924153a3-598f-4310-ad5a-a79218cb0255
mask = make_mask(mask_choice, R_acc);

# ╔═╡ 02f96305-a8b8-423a-8b57-617e3a4eaaf1
let
	f = Figure(size=(1000, 330))
	panel!(f[1, 1], Float64.(mask); title="mask ($(count(mask)) samples, R = $(round(Npix / count(mask), digits=2)))")
	panel!(f[1, 2], log10.(abs.(kspace_8ch[:, :, 1] .* mask) .+ 1e-3); title="coil 1 k-space × mask (log)", colormap=:inferno)
	f
end

# ╔═╡ 53d234ad-19c6-46c0-b3bc-e3c7f430d431
md"""
# 3. Linear operators

## 3.1 An operator acts on vectors

A linear operator ``A`` of size ``m \times n`` takes a **vector** of length ``n`` and returns a vector of length ``m``. Our images are 2D (or 3D for the coils) arrays: we **vectorize** them with `vec` (column-major order: the first index varies the fastest) and go back with `reshape`:

```julia
x = vec(img)                       # Nx × Ny        → vector of length Nx·Ny
coil_imgs = reshape(v, Nx, Ny, Nc) # vector Nx·Ny·Nc → Nx × Ny × Nc
```

The **adjoint** ``A^H`` (`A'`) is the operator that satisfies, for all ``\mathbf{x}`` and ``\mathbf{y}``,

```math
\langle A\mathbf{x}, \mathbf{y}\rangle = \langle \mathbf{x}, A^H\mathbf{y}\rangle
```

For a matrix, it is the conjugate transpose. For an operator, it must be **implemented**: the function `adjoint_test(A)` below checks this relation with random vectors. It is the first test to do on any new operator.
"""

# ╔═╡ 3d2fb6c9-6230-462e-8eaa-25a6c22caae7
"""
	adjoint_test(A)

Relative difference between ⟨Ax, y⟩ and ⟨x, Aᴴy⟩ for random complex vectors x and y (≈ 1e-15 if Aᴴ is correct).
"""
function adjoint_test(A)
	u = randn(ComplexF64, size(A, 2))
	v = randn(ComplexF64, size(A, 1))
	lhs = dot(A * u, v)
	rhs = dot(u, A' * v)
	return abs(lhs - rhs) / abs(lhs)
end

# ╔═╡ 31b0474d-ead4-465a-b40b-e927ce5beaa5
md"""
## 3.2 A small example: the DFT matrix

For a short 1D signal of ``n`` samples, the discrete Fourier transform **is** a matrix: ``W_{jk} = e^{-i2\pi jk/n}``. Applying it costs ``n^2`` operations and ``n^2`` complex numbers of memory; the FFT computes the same product in ``n\log n`` operations **without storing** ``W``: the FFT is an operator.
"""

# ╔═╡ 816d90f1-0a27-4fba-a5f1-f91eaf083ced
let
	n = 8
	W = [cis(-2π * j * k / n) for j in 0:n-1, k in 0:n-1]     # explicit DFT matrix
	s = randn(ComplexF64, n)
	err = norm(W * s - fft(s)) / norm(s)
	f = Figure(size=(700, 330))
	panel!(f[1, 1], real.(W); title="real part of W (n = $(n))", colormap=:RdBu)
	panel!(f[1, 2], imag.(W); title="imaginary part of W", colormap=:RdBu)
	Label(f[2, 1:2], "‖W s − fft(s)‖ / ‖s‖ = $(round(err, sigdigits=2))")
	f
end

# ╔═╡ 1a29b1f3-90d8-4f92-be74-3002e3f9be88
md"""
## 3.3 Building an operator with `LinearOperator`

The package `LinearOperators.jl` (used by MRIReco.jl) builds an operator from **two functions**: the product by ``A`` and the product by ``A^H``:

```julia
A = LinearOperator(ComplexF64, m, n, false, false,
	(res, v) -> (res .= forward(v)),     # prod!   : res = A v      (v of length n, res of length m)
	nothing,                             # tprod!  : transpose (not needed)
	(res, w) -> (res .= adjoint(w)))     # ctprod! : res = Aᴴ w     (w of length m, res of length n)
```

* `m, n`: number of rows (output) and columns (input);
* `false, false`: the operator is not symmetric / not hermitian;
* the functions write their result **in place** in the vector `res` (`res .= ...`).

Once built, `A * v`, `A' * w`, `size(A)`, and the composition `A * B` work as for a matrix. **All the operators of MRIReco.jl are built this way** (for instance `FFTOp` is a `LinearOperator` whose `prod!` calls an FFTW plan).
"""

# ╔═╡ 3cfea02f-502e-4229-acd4-0b20b1b0ee07
md"""
# 4. Part 1 — The sensitivity operator S

## 4.1 The coil images, by hand

``S`` multiplies the image by the sensitivity of each coil and stacks the results:

```math
S\mathbf{x} = \begin{bmatrix} C_1 \odot \mathbf{x} \\ \vdots \\ C_{N_c} \odot \mathbf{x}\end{bmatrix}, \qquad
S^H \begin{bmatrix} \mathbf{z}_1 \\ \vdots \\ \mathbf{z}_{N_c}\end{bmatrix} = \sum_{l} C_l^* \odot \mathbf{z}_l
```

(``\odot``: pixel-by-pixel product). The adjoint is the **coil combination** used for the reference image (section 2).

**Exercise**

1. Write `sens_forward(v)` (image vector of length ``N`` → coil images vector of length ``N N_c``) and `sens_adjoint(w)` (length ``N N_c`` → length ``N``), using `maps_8ch` (``N_x \times N_y \times N_c``), `reshape`, broadcasting (`.*`), `conj` and `sum(...; dims=3)`.
2. Build `S_lo` with `LinearOperator`. What are its numbers of rows and columns?
"""

# ╔═╡ 262ae962-44c0-4f3b-b3c6-8b8e6c8f5a47
sens_forward(v) = missing      # 👉 image (vector N) → coil images (vector N·Nc)

# ╔═╡ 21295e94-5008-4ec4-b748-4015794475d7
solution_folded(md"""
```julia
sens_forward(v) = vec(maps_8ch .* reshape(v, Nx, Ny))
```
""")

# ╔═╡ f6b86cc8-5c29-4841-96f8-fa62d9953a8e
sens_adjoint(w) = missing      # 👉 coil images (vector N·Nc) → image (vector N)

# ╔═╡ 6d5d29b2-bcc5-4c09-bfcf-e90a91dcf642
solution_folded(md"""
```julia
sens_adjoint(w) = vec(sum(conj.(maps_8ch) .* reshape(w, Nx, Ny, Nc), dims=3))
```
""")

# ╔═╡ d6cf24ab-86dc-4daa-83c0-65d9014a97ad
S_lo = missing      # 👉 LinearOperator(ComplexF64, ...)

# ╔═╡ 05654e72-aa76-4494-a24e-077c3e9ee7a7
solution_folded(md"""
```julia
S_lo = LinearOperator(ComplexF64, Npix * Nc, Npix, false, false,
	(res, v) -> (res .= sens_forward(v)),
	nothing,
	(res, w) -> (res .= sens_adjoint(w)));
```
""")

# ╔═╡ 69984513-624d-41d6-b941-c6c5ca91b922
let
	z = vec(img_8ch)
	if ismissing(sens_forward(x_ref)) || ismissing(sens_adjoint(z))
		still_missing(md"Complete `sens_forward` and `sens_adjoint`.")
	elseif length(sens_forward(x_ref)) != Npix * Nc || rel_err(sens_forward(x_ref), vec(maps_8ch .* img)) > 1e-8
		keep_working(md"`sens_forward(x_ref)` should be the vector of the coil images `maps_8ch .* img` (length ``N N_c``).")
	elseif length(sens_adjoint(z)) != Npix || rel_err(sens_adjoint(z), vec(sum(conj.(maps_8ch) .* img_8ch, dims=3))) > 1e-8
		keep_working(md"`sens_adjoint` should return ``\sum_l C_l^* z_l`` (a vector of length ``N``).")
	elseif ismissing(S_lo)
		still_missing(md"The functions are correct: now build `S_lo` with `LinearOperator`.")
	elseif size(S_lo) != (Npix * Nc, Npix)
		keep_working(md"`size(S_lo)` should be $((Npix * Nc, Npix)): $(Npix * Nc) rows (output) and $(Npix) columns (input).")
	elseif adjoint_test(S_lo) > 1e-8
		keep_working(md"The adjoint test fails: check the third function.")
	else
		correct(md"`S_lo` is correct. Adjoint test: $(round(adjoint_test(S_lo), sigdigits=2)).")
	end
end

# ╔═╡ 0a9c1839-5f7d-455c-8312-80bd67cd6118
md"""
## 4.2 The same operator in MRIReco.jl

`SensitivityOp(maps)` expects a 4D array of maps ``N_x \times N_y \times N_z \times N_c`` (here ``N_z = 1``: use `reshape`).

**Exercise** — Build `S` with `SensitivityOp` and compare it with your `S_lo`. Then use `S` in the following.
"""

# ╔═╡ e0d9ef20-5099-4bfb-9921-7331a896e378
S = missing      # 👉 SensitivityOp(...)

# ╔═╡ ca1e13eb-3143-432c-961a-d8e1b9ff3bba
solution_folded(md"""
```julia
S = SensitivityOp(reshape(maps_8ch, Nx, Ny, 1, Nc));
```
""")

# ╔═╡ 4c6623ca-e976-4cd7-a90a-0e3c898b19e5
let
	if ismissing(S)
		still_missing(md"Use `SensitivityOp(reshape(maps_8ch, ...))`.")
	elseif size(S) != (Npix * Nc, Npix)
		keep_working(md"`size(S)` should be $((Npix * Nc, Npix)): check the shape of the maps.")
	elseif rel_err(S * x_ref, vec(maps_8ch .* img)) > 1e-8
		keep_working(md"`S * x` should be the image multiplied by each sensitivity map.")
	else
		d = ready(S_lo) ? md"Difference with your `S_lo`: $(round(rel_err(S * x_ref, S_lo * x_ref), sigdigits=2))." : md""
		correct(md"`S * x` gives the coil images (adjoint test: $(round(adjoint_test(S), sigdigits=2))). $(d)")
	end
end

# ╔═╡ 318a92b8-44db-4c95-8bfe-921fb8ad2fcc
md"""
Coil : $(@bind coil_S Slider(1:Nc, default=1, show_value=true))
"""

# ╔═╡ 9f29bf12-0a24-4bd2-817e-2855a4c1cbe8
if ready(S)
	let
		Sx = reshape(S * x_ref, Nx, Ny, Nc)
		f = Figure(size=(1000, 360))
		panel!(f[1, 1], abs.(Sx[:, :, coil_S]); title="|S x| : coil $(coil_S) (model)")
		panel!(f[1, 2], abs.(img_8ch[:, :, coil_S]); title="measured coil $(coil_S) image")
		panel!(f[1, 3], abs.(Sx[:, :, coil_S] .- img_8ch[:, :, coil_S]); title="difference")
		f
	end
else
	md"⏳ Complete `S`."
end

# ╔═╡ 4ded1770-46e6-492d-ba3f-2293e394c3f6
md"""
## 4.3 ``S^H S`` is not the identity

**Exercise** — Apply ``S^H S`` to an image of ones and display the result. What is it? Compare with the sensitivity maps.
"""

# ╔═╡ 3f2edd73-a4e0-471c-945d-3166e06574e8
SHS_ones = missing      # 👉 Sᴴ S applied to a vector of ones (vector of length N)

# ╔═╡ 2a8e7eb6-d74e-4a6f-a173-f35e60ab2139
solution_folded(md"""
```julia
SHS_ones = S' * (S * ones(ComplexF64, Npix));
```
""")

# ╔═╡ 115d4bb1-387d-4914-aa6a-87d5faf472b5
let
	if !ready(S, SHS_ones)
		still_missing()
	elseif rel_err(SHS_ones, vec(sum(abs2.(maps_8ch), dims=3))) > 1e-8
		keep_working(md"Use `S'` for the adjoint and `ones(ComplexF64, Npix)`.")
	else
		f = Figure(size=(500, 380))
		panel!(f[1, 1], real.(reshape(SHS_ones, Nx, Ny)); title="Sᴴ S 1 = Σ |C_l|²", colormap=:viridis)
		Colorbar(f[1, 2], colormap=:viridis, limits=extrema(real.(SHS_ones)))
		f
	end
end

# ╔═╡ 1bd0c761-929d-42cb-b50d-19fb4dee4333
md"""
**Q1** What is ``S^H S``? Why is it not the identity? What happens to the pixels where all the maps are zero?
""" |> question

# ╔═╡ 2a851eb0-c41a-44ce-8ddc-9e072f50aaf8
answer_folded(md"""
**Q1** ``S^HS`` is a **diagonal** operator: each pixel is multiplied by ``\sum_l |C_l|^2``. It is the identity only if the maps are normalized (``\sum_l |C_l|^2 = 1``), which is not the case here (the maps contain the coil gain). This is why the reference image is divided by ``\sum_l |C_l|^2``. Where all the maps are zero (outside the object), ``S\mathbf{x} = 0`` whatever ``\mathbf{x}``: these pixels are **not encoded** by the acquisition, the reconstruction cannot recover them (the solver leaves them at their initial value, 0).
""")

# ╔═╡ 2baac779-0e7d-4cf0-adf0-e341782447b4
md"""
# 5. Part 2 — The Fourier operator F

## 5.1 The FFT of one image, by hand

The operator ``F_1`` takes a vectorized image (length ``N``), computes its centered 2D FFT, and returns the vectorized k-space (length ``N``). We normalize it by ``1/\sqrt{N}`` so that it is **unitary**: ``F_1^H F_1 = I``, i.e. the adjoint is the inverse FFT multiplied by ``\sqrt{N}``.

The functions `fft2c` and `ifft2c` (centered FFT of an array, section "Helper functions") are given.

**Exercise**

1. Write the functions `fft_forward(v)` (vector → vector) and `fft_adjoint(w)`: `reshape` the vector into an ``N_x \times N_y`` image, apply `fft2c` / `ifft2c`, normalize, and `vec` the result.
2. Build `F1_lo` with `LinearOperator`.
"""

# ╔═╡ ef4a9833-8835-49eb-93f1-49366d95e693
fft_forward(v) = missing      # 👉 image (vector N) → k-space (vector N), unitary

# ╔═╡ 5e23a927-38c8-48e3-9348-603fc9e8a087
solution_folded(md"""
```julia
fft_forward(v) = vec(fft2c(reshape(v, Nx, Ny))) ./ sqrt(Npix)
```
""")

# ╔═╡ caf9cdf3-fbd3-4303-98c5-9502de511f6e
fft_adjoint(w) = missing      # 👉 k-space (vector N) → image (vector N)

# ╔═╡ a88cf958-0783-48a0-bf2d-4a35d3e5cb3e
solution_folded(md"""
```julia
fft_adjoint(w) = vec(ifft2c(reshape(w, Nx, Ny))) .* sqrt(Npix)
```
""")

# ╔═╡ 3528372f-02ea-41d9-8f2e-e4ae0463169b
F1_lo = missing      # 👉 LinearOperator(ComplexF64, ...)

# ╔═╡ da1295be-044e-4c4e-bb1c-1c561bf7790a
solution_folded(md"""
```julia
F1_lo = LinearOperator(ComplexF64, Npix, Npix, false, false,
	(res, v) -> (res .= fft_forward(v)),
	nothing,
	(res, w) -> (res .= fft_adjoint(w)));
```
""")

# ╔═╡ 2488983b-1565-4fd7-b66f-45bad822916f
let
	k_true = vec(fft2c(img)) ./ sqrt(Npix)
	if ismissing(fft_forward(x_ref)) || ismissing(fft_adjoint(k_true))
		still_missing(md"Complete `fft_forward` and `fft_adjoint`.")
	elseif rel_err(fft_forward(x_ref), k_true) > 1e-8
		keep_working(md"`fft_forward(x_ref)` should be `vec(fft2c(img)) / √N`.")
	elseif rel_err(fft_adjoint(k_true), x_ref) > 1e-8
		keep_working(md"`fft_adjoint` should be the inverse of `fft_forward` (inverse FFT × ``\sqrt{N}``).")
	elseif ismissing(F1_lo)
		still_missing(md"The functions are correct: now build `F1_lo` with `LinearOperator`.")
	elseif size(F1_lo) != (Npix, Npix)
		keep_working(md"`size(F1_lo)` should be $((Npix, Npix)).")
	elseif rel_err(F1_lo * x_ref, k_true) > 1e-8
		keep_working(md"`F1_lo * x_ref` is wrong: check the `prod!` function.")
	elseif adjoint_test(F1_lo) > 1e-8
		keep_working(md"The adjoint test fails: check the `ctprod!` function (third function).")
	else
		correct(md"`F1_lo` is the centered unitary 2D FFT. Adjoint test: $(round(adjoint_test(F1_lo), sigdigits=2)), ``\|F_1^H F_1 x - x\| / \|x\|`` = $(round(rel_err(F1_lo' * (F1_lo * x_ref), x_ref), sigdigits=2)).")
	end
end

# ╔═╡ 914815e7-6e30-464c-8772-a8cf8cb9cb1c
md"""
**Q2** Why is the operator normalized (unitary)? What would ``F_1^H F_1`` be without the ``1/\sqrt{N}`` factor?
""" |> question

# ╔═╡ addaacab-9adc-4f8d-abff-03d001cbd0ec
answer_folded(md"""
**Q2** Without normalization, the FFT multiplies the energy by ``N``: ``F^HF = N\,I`` (the adjoint of the FFT is ``N`` times the inverse FFT). With the ``1/\sqrt{N}`` factor, ``F`` is **unitary**: ``F^HF = I``, the adjoint is the inverse, and the norm (the energy, the noise level) is preserved. This keeps the different operators of ``E`` on the same scale and makes the convergence of the iterative solvers and the choice of the regularization ``\lambda`` independent of the image size.
""")

# ╔═╡ 03ad0b3b-6c65-44f3-b816-f5b9cc9588bf
md"""
## 5.2 The same operator in MRIReco.jl

MRIReco.jl provides `FFTOp(T; shape, shift=true, unitary=true)`: `shape` is the size of the **array** the operator works on (``N_x \times N_y``), `shift=true` centers the k-space (as `fftshift`), `unitary=true` applies the ``1/\sqrt{N}`` normalization.

**Exercise** — Create `F1` with `FFTOp` (type `ComplexF64`) and check that it gives the same result as your `F1_lo`.
"""

# ╔═╡ bbefd7f2-d1e8-463e-a5a2-ace9e98dc7b3
F1 = missing      # 👉 FFTOp(...)

# ╔═╡ 7801b306-c1f4-4b64-a0c8-a17f99999c61
solution_folded(md"""
```julia
F1 = FFTOp(ComplexF64; shape=(Nx, Ny));
```
""")

# ╔═╡ 4cb6c6be-d6d6-4d95-b562-80906f8d0d9b
let
	if ismissing(F1)
		still_missing(md"Use `FFTOp(ComplexF64; shape=...)`.")
	elseif size(F1) != (Npix, Npix)
		keep_working(md"`size(F1)` should be $((Npix, Npix)), it is $(size(F1)).")
	elseif rel_err(F1 * x_ref, vec(fft2c(img)) ./ sqrt(Npix)) > 1e-8
		keep_working(md"`F1 * x` should be the centered and **unitary** FFT of the image.")
	else
		d = ready(F1_lo) ? md"Difference with your `F1_lo`: $(round(rel_err(F1 * x_ref, F1_lo * x_ref), sigdigits=2))." : md""
		correct(md"`F1` is the centered unitary 2D FFT (adjoint test: $(round(adjoint_test(F1), sigdigits=2))). $(d)")
	end
end

# ╔═╡ 44b0e255-c9e3-4ee0-92c0-7e0e4b33174e
md"""
!!! warning "From now on"
    Your operators `S_lo` and `F1_lo` do exactly the same thing as MRIReco's `S` and `F1`. **From now on, use the operators of MRIReco.jl** (`S`, `F1`, then `DiagOp`, `SamplingOp`...): they are faster (pre-computed FFT plans, in-place operations, multi-threading) and tested.
"""

# ╔═╡ 40e71f2f-29d2-44c8-adfb-63a94a214e1c
md"""
## 5.3 From one image to all the coils: replicating ``F_1``

``F_1`` works on **one** image (a vector of length ``N``). But the input of ``F`` is the output of ``S``: the ``N_c`` coil images **stacked** one after the other in a single vector of length ``N\,N_c``:

```math
S\mathbf{x} = \begin{bmatrix} \mathbf{z}_1 \\ \mathbf{z}_2 \\ \vdots \\ \mathbf{z}_{N_c} \end{bmatrix}
\quad\text{(coil image } l\text{ = entries } (l-1)N+1 \text{ to } lN\text{)}
```

We want the FFT of **each** coil image, separately: ``F`` must apply ``F_1`` to the first block of ``N`` values, then ``F_1`` to the second block, etc. As a matrix, ``F`` is **block-diagonal**: ``F_1`` repeated ``N_c`` times on the diagonal, and zeros elsewhere (the k-space of coil 1 does not depend on the image of coil 2):
"""

# ╔═╡ b3db522f-bd1e-4289-8307-bdc325790314
let
	n = 4                                   # number of coils drawn
	f = Figure(size=(1150, 560))
	ax = Axis(f[1, 1], aspect=DataAspect())
	hidedecorations!(ax); hidespines!(ax)
	# --- block matrix in [0, n] × [0, n]
	for i in 1:n, j in 1:n
		isd = i == j
		poly!(ax, Rect(j - 1, n - i, 1, 1), color=isd ? (:firebrick, 0.35) : (:gray, 0.05), strokecolor=:gray40, strokewidth=1)
		text!(ax, j - 0.5, n - i + 0.5, text=isd ? "F₁" : "0", align=(:center, :center), fontsize=isd ? 26 : 18, color=isd ? :firebrick : :gray60)
	end
	text!(ax, n / 2, n + 0.25, text="F  (N·Nc × N·Nc)", align=(:center, :bottom), fontsize=17, font=:bold)
	text!(ax, n / 2, -0.25, text="(only $(n) of the $(Nc) coils drawn)", align=(:center, :top), fontsize=12, color=:gray40)
	text!(ax, n + 0.6, n / 2, text="×", align=(:center, :center), fontsize=44)
	# --- thumbnails : one row per coil
	h = 0.9                                 # height of a thumbnail
	wd = h * Nx / Ny                        # width (aspect of the image)
	x1, x2 = n + 1.2, n + 3.6               # left of the two columns of thumbnails
	text!(ax, x2 - 0.6, n / 2, text="=", align=(:center, :center), fontsize=44)
	for l in 1:n
		yb = n - l + 0.05
		heatmap!(ax, range(x1, x1 + wd, Nx), range(yb, yb + h, Ny), abs.(maps_8ch[:, :, l] .* img), colormap=:grays)
		text!(ax, x1 + wd + 0.1, yb + h / 2, text="z$(l)", align=(:left, :center), fontsize=18)
		heatmap!(ax, range(x2, x2 + wd, Nx), range(yb, yb + h, Ny), log10.(abs.(fft2c(maps_8ch[:, :, l] .* img)) .+ 1e-3), colormap=:inferno)
		text!(ax, x2 + wd + 0.1, yb + h / 2, text="F₁ z$(l)", align=(:left, :center), fontsize=18)
	end
	text!(ax, x1 + wd / 2 + 0.2, n + 0.25, text="S x : stacked coil images\n(vector of length N·Nc)", align=(:center, :bottom), fontsize=14)
	text!(ax, x2 + wd / 2 + 0.3, n + 0.25, text="F S x : stacked k-spaces\n(vector of length N·Nc)", align=(:center, :bottom), fontsize=14)
	xlims!(ax, -0.3, x2 + wd + 1.2)
	ylims!(ax, -0.7, n + 1.1)
	f
end

# ╔═╡ d1a6bb53-a779-4b5c-8922-ff656e1f0d86
md"""
In code, this is exactly the loop

```julia
for l in 1:Nc
	kspaces[:, :, l] = fft2c(coil_imgs[:, :, l]) / √N       # = F₁ applied to coil image l
end
```

but written as **one** operator, that can be composed with ``S`` and ``P``. `DiagOp(op, n)` builds the block-diagonal operator with `op` repeated ``n`` times.

**Exercise** — Build `F` with `DiagOp`.
"""

# ╔═╡ 4f5ba549-ba32-4a9b-bc6d-45eacc0bdc06
F = missing      # 👉 DiagOp(...)

# ╔═╡ 6aa8bb08-88c7-4dce-9805-8f1f3bbbe30a
solution_folded(md"""
```julia
F = DiagOp(F1, Nc);
```
""")

# ╔═╡ 7034379a-f671-4172-afeb-f3f924d7c51a
let
	if !ready(F1)
		still_missing(md"Complete `F1` first.")
	elseif ismissing(F)
		still_missing(md"Use `DiagOp(F1, Nc)`.")
	elseif size(F) != (Npix * Nc, Npix * Nc)
		keep_working(md"`size(F)` should be $((Npix * Nc, Npix * Nc)).")
	elseif rel_err(F * vec(img_8ch), vec(kspace_8ch) ./ sqrt(Npix)) > 1e-8
		keep_working(md"`F` applied to the coil images `img_8ch` should give back the measured k-spaces (divided by ``\sqrt{N}``).")
	else
		correct(md"`F` applied to the measured coil images gives back the measured k-spaces (÷ ``\sqrt{N}``). Adjoint test: $(round(adjoint_test(F), sigdigits=2)).")
	end
end

# ╔═╡ 19f1cadc-7808-4540-a6ef-581ffc899841
md"""
## 5.4 Fully sampled encoding ``F S``

**Exercise** — Compose the two operators to get the fully sampled encoding `E_full` (``N \to N N_c``). The composition of operators is written with `*`, as for matrices. Which one is applied first?
"""

# ╔═╡ 753c2a64-cfc6-4dfc-a080-725bc89249df
E_full = missing      # 👉

# ╔═╡ 6fe2bff6-ab0c-4d2f-aab0-846bb25cc0ec
solution_folded(md"""
```julia
E_full = F * S;
```
""")

# ╔═╡ d632b72a-57b5-4db7-80cf-e9b09b141cfd
let
	if !ready(F, S, E_full)
		still_missing()
	elseif size(E_full) != (Npix * Nc, Npix)
		keep_working(md"`E_full` goes from the image (``N``) to the coil k-spaces (``N N_c``): check the order of the product.")
	else
		err = rel_err(E_full * x_ref, vec(kspace_8ch) ./ sqrt(Npix))
		if err < 0.2
			correct(md"``\|F S x - k_{measured}/\sqrt{N}\| / \|k_{measured}/\sqrt{N}\|`` = $(round(err, digits=3)): the model reproduces the measured k-spaces, up to the **noise** and the errors of the maps (they are estimated from the data).")
		else
			keep_working(md"The error ($(round(err, digits=3))) is too large: check `F` and `S`.")
		end
	end
end

# ╔═╡ eb19c748-58a8-4d5e-b3b3-6b5d295c01c1
md"""
# 6. Part 3 — The sampling operator P

``P`` keeps the acquired samples of the ``N_c`` coil k-spaces (a vector of length ``N N_c``) and drops the others. MRIReco's `SamplingOp(ComplexF64; pattern=idx, shape=(Nx, Ny, Nc))` needs the list `idx` of the **positions** (indices) of the acquired samples in this vector. We build it in two steps.

## 6.1 Step 1: a 3D mask

`mask` is a 2D array (``N_x \times N_y``) of `true` (acquired) / `false` (not acquired), the same for all the coils. The vector ``F S\mathbf{x}`` contains the ``N_c`` k-spaces: we need a **3D mask** of size ``N_x \times N_y \times N_c``, i.e. `mask` copied ``N_c`` times along the 3rd dimension. This is what `repeat` does: `repeat(A, 1, 1, n)` keeps the first two dimensions (× 1) and repeats ``n`` times along the third.

**Exercise** — Build `mask3D`.
"""

# ╔═╡ b8a28b8a-de41-445d-b109-8ca763333fa3
mask3D = missing      # 👉 repeat(...)

# ╔═╡ 5cdef50a-22c4-426e-95e7-d5549efad694
solution_folded(md"""
```julia
mask3D = repeat(mask, 1, 1, Nc);
```
""")

# ╔═╡ 7c5ea117-7366-4384-bee8-bcbdd1308d79
let
	if ismissing(mask3D)
		still_missing(md"Use `repeat(mask, 1, 1, Nc)`.")
	elseif size(mask3D) != (Nx, Ny, Nc)
		keep_working(md"`size(mask3D)` should be $((Nx, Ny, Nc)), it is $(size(mask3D)).")
	elseif any(mask3D[:, :, l] != mask for l in 1:Nc)
		keep_working(md"Each `mask3D[:, :, l]` should be equal to `mask`.")
	else
		correct(md"`mask3D` contains $(count(mask3D)) acquired samples ($(count(mask)) per coil × $(Nc) coils).")
	end
end

# ╔═╡ c0982987-d045-47ad-9bce-9a1423452563
md"""
## 6.2 Step 2: the indices of the acquired samples

`vec(mask3D)` puts the 3D mask in the **same order** as the vector ``FS\mathbf{x}`` (first index fastest, then the second, then the coil). `findall(v)` returns the indices of the `true` entries of a Boolean vector. A small example with a 2 × 2 mask and 2 coils:
"""

# ╔═╡ 918123cd-e103-44e7-a547-76a3fe6781ae
let
	m = [true false; false true]        # 2×2 mask (true = acquired)
	m3 = repeat(m, 1, 1, 2)             # copied for 2 coils : 2×2×2
	(vec_m3 = vec(m3), idx = findall(vec(m3)))
end

# ╔═╡ 2422a7bb-90ce-4df4-add0-0602b1d18109
md"""
The vectorized 3D array has 8 entries: 1 to 4 for coil 1, 5 to 8 for coil 2. The acquired samples are at the positions 1, 4 (coil 1) and 5, 8 (coil 2).

**Exercise** — Compute `idx` from `mask3D`.
"""

# ╔═╡ 60e62ae8-5056-4491-b77d-1facccc0f874
idx = missing      # 👉 findall(...)

# ╔═╡ b38031e4-6008-4b94-8008-06c0cecc792e
solution_folded(md"""
```julia
idx = findall(vec(mask3D));
```
""")

# ╔═╡ a674fdf1-ba37-48fa-ab38-4a596807c071
let
	if !ready(mask3D, idx)
		still_missing()
	elseif length(idx) != count(mask) * Nc
		keep_working(md"There should be $(count(mask) * Nc) indices (`count(mask)` × `Nc`), there are $(length(idx)).")
	elseif !(idx == findall(vec(repeat(mask, 1, 1, Nc))))
		keep_working(md"Wrong indices: `findall` of the vectorized 3D mask.")
	else
		correct(md"``M`` = $(length(idx)) acquired samples ($(count(mask)) per coil).")
	end
end

# ╔═╡ 70018704-8b93-40d2-a021-8397651f05c3
md"""
## 6.3 Step 3: the sampling operator

**Exercise** — Build `P` with `SamplingOp`. Its input is a vector of length ``N N_c`` (`shape=(Nx, Ny, Nc)`), its output the ``M`` acquired samples.
"""

# ╔═╡ 14bf9f04-fa03-41a2-9ea7-d5067d67634f
P = missing      # 👉 SamplingOp(ComplexF64; pattern=..., shape=...)

# ╔═╡ 16183df3-9838-405e-8634-77946ab50c3c
solution_folded(md"""
```julia
P = SamplingOp(ComplexF64; pattern=idx, shape=(Nx, Ny, Nc));
```
""")

# ╔═╡ a829e1d0-2d93-4cf1-bdbd-2568b69ef332
let
	if !ready(idx, P)
		still_missing()
	elseif size(P) != (length(idx), Npix * Nc)
		keep_working(md"`size(P)` should be $((length(idx), Npix * Nc)).")
	elseif P * vec(kspace_8ch) != kspace_8ch[repeat(mask, 1, 1, Nc)]
		keep_working(md"`P * k` should return the acquired samples of `k`.")
	else
		correct(md"`P` keeps the $(size(P, 1)) acquired samples. Adjoint test: $(round(adjoint_test(P), sigdigits=2)).")
	end
end

# ╔═╡ c0b91ab7-56af-49ac-b1d6-78a7d3238211
md"""
**Q3** What does ``P^H`` do? What is ``P^H P``? And ``P P^H``? Use the figure below (coil 1 of the measured k-space ``\mathbf{k}``).
""" |> question

# ╔═╡ 2290062b-8266-4914-9e39-451baef96db5
if ready(P)
	let
		k = vec(kspace_8ch)
		Pk = P * k                    # M samples
		PHPk = P' * Pk                # back in the full k-space
		PPHPk = P * PHPk              # selected again
		M1 = count(mask)              # samples of coil 1
		r(v) = reshape(v, Nx, Ny, Nc)
		kref = log10(maximum(abs, k))
		f = Figure(size=(1400, 420))
		panel!(f[1, 1], log10.(abs.(r(k)[:, :, 1]) .+ eps()); title="k (coil 1)\nvector of length N·Nc = $(Npix * Nc)", colormap=:inferno, colorrange=(kref - 4, kref))
		ax = Axis(f[1, 2], title="P k : vector of length M = $(length(Pk))\n(first $(M1) values = coil 1)", xlabel="index in P k", ylabel="|value| (log)", yscale=log10)
		lines!(ax, 1:M1, abs.(Pk[1:M1]) .+ eps(), linewidth=0.5)
		panel!(f[1, 3], log10.(abs.(r(PHPk)[:, :, 1]) .+ eps()); title="Pᴴ P k (coil 1)\nback to length N·Nc, zeros elsewhere", colormap=:inferno, colorrange=(kref - 4, kref))
		panel!(f[1, 4], Float64.(r(P' * ones(ComplexF64, length(Pk)))[:, :, 1] .!= 0); title="Pᴴ P = multiplication by the mask")
		Label(f[2, 1:4], "‖P Pᴴ (P k) − P k‖ = $(round(norm(PPHPk - Pk), sigdigits=2))   →   P Pᴴ = I (identity of size M)", fontsize=15)
		colsize!(f.layout, 2, Relative(0.3))
		f
	end
else
	md"⏳ Complete `P`."
end

# ╔═╡ efa6d633-74f7-495f-b63e-c1244df7988e
answer_folded(md"""
**Q3** ``P^H`` puts the acquired samples back at their positions in the full k-space and fills the missing ones with **zeros** (zero-filling). ``P^HP`` is diagonal: it multiplies the full k-space by the mask (it is a projection, not the identity: the missing samples are lost). ``PP^H = I_M``: putting the samples in the full k-space and selecting them again gives back the same samples.
""")

# ╔═╡ 9b8bb9a9-db83-4850-8526-1a95b78c51c1
md"""
## 6.4 The encoding operator and the raw data

**Exercise** — Build the complete encoding operator `E` (``N \to M``) and the **raw data** `y`: the acquired samples of the measured k-spaces `kspace_8ch`. Be careful with the normalization of the FFT: the data must be on the same scale as ``E\mathbf{x}``.
"""

# ╔═╡ 350b3583-3131-43d0-b4b6-40f51b12f06d
E = missing      # 👉 encoding operator

# ╔═╡ 080be113-1939-4e02-aaf1-b382c836349f
solution_folded(md"""
```julia
E = P * F * S;
```
""")

# ╔═╡ a9f1d887-08a0-483c-9ae2-6a746d3fdac0
y = missing      # 👉 raw data (vector of length M)

# ╔═╡ 81cc0cb6-50a0-46ae-a5a1-c5a52b481f24
solution_folded(md"""
```julia
y = P * vec(kspace_8ch) ./ sqrt(Npix);
```
""")

# ╔═╡ 8cd5b034-77a5-4b1b-a94e-98abe1dd11e7
let
	if !ready(E, y)
		still_missing()
	elseif size(E) != (length(idx), Npix)
		keep_working(md"`size(E)` should be $((length(idx), Npix)).")
	elseif length(y) != size(E, 1)
		keep_working(md"`y` must have one entry per acquired sample ($(size(E, 1))).")
	elseif rel_err(y, kspace_8ch[repeat(mask, 1, 1, Nc)] ./ sqrt(Npix)) > 1e-8
		keep_working(md"`y` must contain the acquired samples of `kspace_8ch`, on the scale of the unitary FFT (÷ ``\sqrt{N}``).")
	else
		err = rel_err(E * x_ref, y)
		correct(md"``\|E x - y\| / \|y\|`` = $(round(err, digits=3)) (noise and errors of the maps). Adjoint test of ``E``: $(round(adjoint_test(E), sigdigits=2)).")
	end
end

# ╔═╡ e1b712bf-d0af-4d5b-9df1-a73e2c164b89
md"""
## 6.5 The encoding pipeline, with your operators

The same figure as in section 1.2, computed with **your** operators: ``\mathbf{x} \to S\mathbf{x} \to FS\mathbf{x} \to PFS\mathbf{x}`` (the last step is displayed with ``P^H``, i.e. with zeros at the missing samples).
"""

# ╔═╡ a2b25605-11f2-4c60-9892-ba5f351c02a9
if ready(S, F, P)
	let
		Sx = S * x_ref
		FSx = F * Sx
		PFSx = P' * (P * FSx)          # displayed in the full k-space (zero-filled)
		r(v) = reshape(v, Nx, Ny, Nc)
		pipeline_figure(img, r(Sx), r(FSx), r(PFSx); title="Your operators: E x = P F S x")
	end
else
	md"⏳ Complete `S`, `F` and `P`."
end

# ╔═╡ 94d383ad-6825-426a-8a54-49326a7aaf33
md"""
## 6.6 The adjoint is not the inverse

The simplest "reconstruction" is ``E^H\mathbf{y} = S^H F^H P^H \mathbf{y}``: zero-filling, inverse FFT of each coil, coil combination. Following the operators **backwards**:
"""

# ╔═╡ 12f20ab8-ffdc-4175-8dbf-26d4181a472d
if ready(E, y, S, F, P)
	let
		PHy = P' * y
		FHPHy = F' * PHy
		EHy = S' * FHPHy
		r(v) = reshape(v, Nx, Ny, Nc)
		w = vec(sum(abs2.(maps_8ch), dims=3)) .+ eps()
		f = Figure(size=(1200, 330))
		panel!(f[1, 1], log10.(abs.(r(PHy)[:, :, 1]) .+ 1e-6); title="Pᴴ y (coil 1, log)", colormap=:inferno)
		panel!(f[1, 2], abs.(r(FHPHy)[:, :, 1]); title="Fᴴ Pᴴ y (coil 1)")
		panel!(f[1, 3], abs.(reshape(EHy ./ w, Nx, Ny)); title="Eᴴ y / Σ|C|² (aliased)")
		panel!(f[1, 4], abs.(img); title="reference")
		f
	end
else
	md"⏳ Complete `E` and `y`."
end

# ╔═╡ 44463963-d561-4bad-b6a9-6dfc820eac29
md"""
**Q4** Explain the artefacts of ``E^H\mathbf{y}`` for each sampling mask of section 2.1 (regular, random, Poisson disc). Why is ``E^H`` not the inverse of ``E``?
""" |> question

# ╔═╡ f3c6a63d-3978-4806-9431-916571249440
answer_folded(md"""
**Q4** ``E^H\mathbf{y}`` is the zero-filled reconstruction combined with the maps. With **regular** lines, the PSF of the mask has ``R`` peaks: the image is folded ``R`` times along ``y`` (coherent aliasing, the ACS lines add a blurred copy). With **random** lines or a **Poisson disc**, the PSF has one main peak and a low, noise-like background: the aliasing is spread as **incoherent** artefacts. With undersampling, ``E^HE = S^HF^HP^HPFS \neq I`` (``P^HP`` is a mask, not the identity): the adjoint only "back-projects" the data, it does not invert the encoding. The inverse problem must be **solved** (section 7), using the coil sensitivities to separate the superimposed pixels.
""")

# ╔═╡ fd83fa23-62b8-4a86-92d3-68399540eb86
md"""
# 7. Reconstruction: conjugate gradient

## 7.1 The least-squares problem

We look for the image that best explains the data:

```math
\hat{\mathbf{x}} = \arg\min_{\mathbf{x}} \|E\mathbf{x} - \mathbf{y}\|_2^2 + \lambda\|\mathbf{x}\|_2^2
\quad\Longleftrightarrow\quad (E^H E + \lambda I)\,\hat{\mathbf{x}} = E^H\mathbf{y}
```

``E^HE + \lambda I`` is Hermitian and positive: the system is solved with the **conjugate gradient** (CG), which only applies ``E`` and ``E^H`` at each iteration (CG-SENSE, Pruessmann et al., MRM 2001). The function is given: it works with **any** linear operator.
"""

# ╔═╡ 7f3c1709-35cf-4c40-9f8f-4204c803a59b
"""
	cg(E, y; iters=20, λ=0.0, callback=x -> nothing)

Conjugate gradient on the normal equations (EᴴE + λI) x = Eᴴy, starting from x = 0.
Returns the image (vector) and the relative norm of the residual at each iteration.
`callback(x)` is called after each iteration (e.g. to compute the error).
"""
function cg(E, y; iters=20, λ=0.0, callback=x -> nothing)
	b = E' * y
	x = zeros(eltype(b), length(b))
	r = copy(b)                    # residual b - (EᴴE + λI) x, with x = 0
	p = copy(r)                    # search direction
	rr = real(dot(r, r))
	res = [sqrt(rr)]
	for _ in 1:iters
		Ap = E' * (E * p) .+ λ .* p
		α = rr / real(dot(p, Ap))
		x .+= α .* p
		r .-= α .* Ap
		rr_new = real(dot(r, r))
		p .= r .+ (rr_new / rr) .* p
		rr = rr_new
		push!(res, sqrt(rr))
		callback(x)
	end
	return x, res ./ res[1]
end

# ╔═╡ c3f4078d-cef2-40c4-96e1-6b70f47b8bc9
md"""
## 7.2 Validate your operator

Number of CG iterations : $(@bind n_iter Slider(1:50, default=10, show_value=true))

Regularization ``\lambda`` : $(@bind λ_cg Select([0.0, 0.01, 0.1, 1.0]))
"""

# ╔═╡ 7a73680f-8603-4aa2-87d2-a210ff801350
if ready(E, y)
	errs_cg = Float64[]
	x_cg, res_cg = cg(E, y; iters=n_iter, λ=λ_cg, callback=x -> push!(errs_cg, img_err(x)))
else
	errs_cg, x_cg, res_cg = missing, missing, missing
end;

# ╔═╡ 1192196e-9a77-45b8-afc8-85058830b9d4
let
	if !ready(x_cg)
		still_missing(md"Complete `E` and `y` (section 6.4).")
	else
		x_ref_cg, _ = cg(E_reference, y_reference; iters=n_iter, λ=λ_cg)
		d = rel_err(x_cg, x_ref_cg)
		if d < 1e-6
			correct(md"Your reconstruction is identical to the reference CG-SENSE reconstruction (relative difference $(round(d, sigdigits=2))): your operator ``E`` and your data ``\mathbf{y}`` are correct!")
		else
			keep_working(md"Your reconstruction differs from the reference (relative difference $(round(d, digits=3))): check the order of the operators and the normalization of `y`.")
		end
	end
end

# ╔═╡ 75770b78-c9c7-42b3-966d-19df66feb81c
if ready(x_cg)
	let
		w = vec(sum(abs2.(maps_8ch), dims=3)) .+ eps()
		xa = (E' * y) ./ w
		cr = (0, maximum(abs, img))
		f = Figure(size=(1300, 650))
		panel!(f[1, 1], abs.(img); title="reference", colorrange=cr)
		panel!(f[1, 2], abs.(reshape(xa, Nx, Ny)); title="Eᴴy / Σ|C|² (error $(round(100img_err(xa), digits=1)) %)", colorrange=cr)
		panel!(f[1, 3], abs.(reshape(x_cg, Nx, Ny)); title="CG, $(n_iter) iterations (error $(round(100errs_cg[end], digits=1)) %)", colorrange=cr)
		panel!(f[1, 4], abs.(reshape(x_cg .- x_ref, Nx, Ny)); title="|CG − reference| × 5", colorrange=cr ./ 5)
		ax = Axis(f[2, 1:2], xlabel="iteration", ylabel="relative residual", yscale=log10, title="Convergence of the CG (mask: $(mask_choice), R = $(R_acc), λ = $(λ_cg))")
		scatterlines!(ax, 0:length(res_cg)-1, res_cg)
		ax2 = Axis(f[2, 3:4], xlabel="iteration", ylabel="error vs reference (%)", title="Error of the image")
		scatterlines!(ax2, 1:length(errs_cg), 100 .* errs_cg, color=:firebrick)
		rowsize!(f.layout, 2, Relative(0.35))
		f
	end
end

# ╔═╡ 8e13fa39-b12a-4ccd-8f93-46f5607aff61
md"""
!!! note "About the error"
    The reference image is computed from the fully sampled data: it contains **noise**. An undersampled reconstruction can not reach an error of 0 %: with all the samples (``R = 1``) the CG gives back the reference, and a reconstruction with ``R = 2`` that keeps an error of a few % is already **very good** (the difference is noise).
"""

# ╔═╡ 10ecc633-5ab4-463a-8bcf-27cfce85863d
md"""
**Q5** Change the number of iterations, the mask and ``R`` (section 2.1).

1. How does the error evolve with the number of iterations? Why can it increase again after many iterations when ``\lambda = 0``?
2. Compare the regular, random and Poisson-disc masks at ``R = 2`` and ``R = 4``. Up to which ``R`` is the reconstruction acceptable?
3. What is the effect of ``\lambda``?
""" |> question

# ╔═╡ 364bae6d-9c32-4032-8aa5-60f806773331
answer_folded(md"""
**Q5**
1. The first iterations recover the low spatial frequencies and unfold the image: the error decreases quickly. Then the CG starts to fit the **noise**, amplified by the inversion (g-factor): when ``E^HE`` is ill-conditioned (large ``R``), the error increases again after an optimum (**semi-convergence**). Stopping early acts as a regularization.
2. With the regular mask at ``R = 2``, the error is ≈ 6 % after 10 iterations, close to the noise level of the reference: the reconstruction **works**. At ``R = 4``, the best error is ≈ 17 % (around 10 iterations) and it increases to more than 20 % after 20 iterations: the image is visibly noisier and residual folding remains where the coils cannot separate the superimposed pixels. It is **not acceptable** for 8 coils with an unregularized CG: ``R = 4`` along a single direction is at the limit of this coil (most clinical protocols use ``R`` = 2–3 in 2D). The random lines are worse than the regular lines here (no gain in incoherence with a least-squares reconstruction, and larger gaps between some lines); the 2D Poisson disc spreads the undersampling along both directions and uses the coil sensitivities in both directions. Going further requires a **regularization** (Tikhonov, or sparsity: compressed sensing, lesson 3-2).
3. ``\lambda`` (Tikhonov) limits the noise amplification and the semi-convergence, but biases the solution towards 0 (loss of contrast and of signal where the encoding is weak). A better prior (sparsity in the wavelet domain: compressed sensing) keeps the edges.
""")

# ╔═╡ ec76b2e4-21f5-450c-892c-38c6c917bfa9
md"""
# 8. Non-Cartesian acquisition: radial CG-SENSE

## 8.1 Only the Fourier operator changes

In a **radial** acquisition, the k-space is sampled along spokes through the center: the samples are not on the Cartesian grid, so the FFT cannot be used. The **NUFFT** (non-uniform FFT) computes the Fourier transform of the image at any position ``\mathbf{k}_j``:

```math
y_j = \sum_{\mathbf{r}} x(\mathbf{r})\, e^{-i2\pi \mathbf{k}_j\cdot\mathbf{r}}
```

It directly gives the acquired samples: it replaces **both** ``F`` and ``P``. The encoding operator becomes

```math
E_{rad} = \mathcal{N}\,S, \qquad \mathcal{N} = \begin{bmatrix} \mathcal{N}_1 & & \\ & \ddots & \\ & & \mathcal{N}_1 \end{bmatrix} \quad (\text{one NUFFT per coil, as in section 5.3})
```

## 8.2 The radial dataset

The radial data are simulated from the **fully sampled coil images** (so they contain the real noise of each coil): `n_spokes` spokes of ``N_r`` samples over 180°. The positions of the samples (`nodes`, a ``2 \times N_r n_{spokes}`` matrix in cycles/pixel, between −0.5 and 0.5) and the data `y_rad` (vector of length ``N_r n_{spokes} N_c``, coil after coil) are given.

Number of spokes : $(@bind n_spokes Select([32, 64, 96, 128, 192, 256], default=96)) (Nyquist: ≈ π/2 × $(max(Nx, Ny)) ≈ $(round(Int, π / 2 * max(Nx, Ny))) spokes)
"""

# ╔═╡ fc254943-fb63-4f85-9ab8-8cd7a33ec6f4
nodes, y_rad, dcf = radial_data(n_spokes);

# ╔═╡ db2caaff-3c05-4686-9546-6de5afa68034
let
	f = Figure(size=(1000, 380))
	ax = Axis(f[1, 1], aspect=DataAspect(), title="trajectory ($(n_spokes) spokes, every 4th sample shown)", xlabel="kx (cycles/pixel)", ylabel="ky")
	scatter!(ax, nodes[1, 1:4:end], nodes[2, 1:4:end], markersize=2)
	ax2 = Axis(f[1, 2], title="data of coil 1 (|y|, log)", xlabel="sample index", yscale=log10)
	n1 = size(nodes, 2)
	lines!(ax2, 1:n1, abs.(y_rad[1:n1]) .+ eps(), linewidth=0.5)
	f
end

# ╔═╡ a770d20d-eb37-4cb1-990b-7ebefc3412c7
md"""
## 8.3 The NUFFT operator

MRIReco provides `NFFTOp(ComplexF64; shape=(Nx, Ny), nodes=nodes)`: a `LinearOperator` from the image (length ``N``) to the samples at `nodes`.

**Exercise**

1. Build the NUFFT operator `N1` for one image.
2. Build `E_rad` = (one NUFFT per coil) × `S`, as in section 5.3.
"""

# ╔═╡ d9bc5bfc-24f6-4dcb-8a70-b24cb89cf3a5
N1 = missing      # 👉 NFFTOp(...)

# ╔═╡ 16512786-17b7-41fa-9bbf-d0abd775526b
solution_folded(md"""
```julia
N1 = NFFTOp(ComplexF64; shape=(Nx, Ny), nodes=nodes);
```
""")

# ╔═╡ 172bec7c-e2d7-4300-a2a3-8e1a59c76757
E_rad = missing      # 👉 encoding operator of the radial acquisition

# ╔═╡ 074b6ffd-f10a-4421-bb55-fbc94f441c7d
solution_folded(md"""
```julia
E_rad = DiagOp(N1, Nc) * S;
```
""")

# ╔═╡ 551a4788-f991-4d6b-9568-8f2f34413566
let
	if !ready(N1)
		still_missing()
	elseif size(N1) != (size(nodes, 2), Npix)
		keep_working(md"`size(N1)` should be $((size(nodes, 2), Npix)).")
	elseif !ready(E_rad)
		still_missing(md"`N1` is correct, now build `E_rad`.")
	elseif size(E_rad) != (length(y_rad), Npix)
		keep_working(md"`size(E_rad)` should be $((length(y_rad), Npix)): one NUFFT per coil (`DiagOp`), applied after `S`.")
	elseif rel_err(E_rad * x_ref, E_rad_reference * x_ref) > 1e-6
		keep_working(md"`E_rad * x` is wrong: check the order of the operators.")
	else
		correct(md"`E_rad` is correct: $(size(E_rad, 1)) samples. Adjoint test: $(round(adjoint_test(E_rad), sigdigits=2)). ``\|E_{rad} x - y_{rad}\| / \|y_{rad}\|`` = $(round(rel_err(E_rad * x_ref, y_rad), digits=3)).")
	end
end

# ╔═╡ 0f74cb5b-9c2d-4b58-9bf3-74028750bf1c
md"""
## 8.4 Density compensation: adjoint vs iterative

The radial spokes all cross the center: the **density** of the samples is much higher in the center of k-space (``\propto 1/|k|``) than at the edges. The adjoint ``E_{rad}^H\mathbf{y}`` sums all the samples with the same weight: the low frequencies are over-weighted and the image is **blurred**. The **density compensation function** (DCF) ``w_j`` gives each sample a weight inversely proportional to the local density; for a radial trajectory, ``w_j \propto |\mathbf{k}_j|`` (the "ramp", vector `dcf`, given, normalized to a maximum of 1).

**Adjoint (gridding) reconstruction**: the weights are applied **once**:

```math
\hat{\mathbf{x}}_{grid} = E_{rad}^H\, W\, \mathbf{y}, \qquad W = \text{diag}(w_j)
```

**Iterative reconstruction**: the DCF is used to **weight** the least-squares problem:

```math
\hat{\mathbf{x}} = \arg\min_{\mathbf{x}} \|W^{1/2}(E_{rad}\mathbf{x} - \mathbf{y})\|_2^2
\quad\Longleftrightarrow\quad E_{rad}^H\, W\, E_{rad}\,\hat{\mathbf{x}} = E_{rad}^H\, W\, \mathbf{y}
```

We solve it with the **same** CG, with the weighted operator ``\tilde{E} = W^{1/2}E_{rad}`` and the weighted data ``\tilde{\mathbf{y}} = W^{1/2}\mathbf{y}``: the CG computes ``\tilde{E}^H\tilde{E} = E^H W^{1/2} W^{1/2} E = E^H W E`` and ``\tilde{E}^H\tilde{\mathbf{y}} = E^H W \mathbf{y}``. The weights appear **twice** (once in ``\tilde{E}``, once in ``\tilde{E}^H``): this is why each one is a **square root** — the product gives back ``W``, the same weighting as in the gridding reconstruction.

**Exercise**

1. Compute the gridding reconstruction `x_grid` (``E^H W \mathbf{y}``) and the plain adjoint `x_adj` (``E^H\mathbf{y}``). `dcf` has one weight per sample of **one** coil: repeat it for the ``N_c`` coils.
2. Build the weighting operator `Wsqrt` = ``W^{1/2}`` with `WeightingOp(ComplexF64; weights=..., rep=Nc)` (`rep` repeats the weights for each coil; the weights must be complex numbers: `ComplexF64.(...)`).
"""

# ╔═╡ e5e148fb-676c-4d6d-86c1-4fec2ada1540
x_adj = missing      # 👉 Eᴴ y

# ╔═╡ bc97c742-88a2-4780-8ad6-0d46e65ffbce
solution_folded(md"""
```julia
x_adj = E_rad' * y_rad;
```
""")

# ╔═╡ d2b5cda9-ce6b-4ab5-8115-eaebc4dcc244
x_grid = missing     # 👉 Eᴴ W y

# ╔═╡ 8e034340-7683-4df7-839b-5b291317b022
solution_folded(md"""
```julia
x_grid = E_rad' * (repeat(dcf, Nc) .* y_rad);
```
""")

# ╔═╡ cb43bb7d-300e-4f40-b662-601cfe4950bd
Wsqrt = missing      # 👉 WeightingOp(...)

# ╔═╡ dc930733-b22c-4096-929e-2750f2967813
solution_folded(md"""
```julia
Wsqrt = WeightingOp(ComplexF64; weights=ComplexF64.(sqrt.(dcf)), rep=Nc);
```
""")

# ╔═╡ be396ed7-7a16-416e-ba8c-fa9cb6d33530
let
	if !ready(E_rad, x_adj, x_grid)
		still_missing()
	elseif rel_err(x_grid, E_rad_reference' * (repeat(dcf, Nc) .* y_rad)) > 1e-6
		keep_working(md"`x_grid` should be ``E^H W \mathbf{y}``: multiply each sample of `y_rad` by its weight (`repeat(dcf, Nc)`).")
	elseif !ready(Wsqrt)
		still_missing(md"`x_adj` and `x_grid` are correct: now build `Wsqrt`.")
	elseif size(Wsqrt) != (length(y_rad), length(y_rad)) || rel_err(Wsqrt * y_rad, repeat(sqrt.(dcf), Nc) .* y_rad) > 1e-8
		keep_working(md"`Wsqrt * y_rad` should multiply each sample by the **square root** of its weight, for all the coils.")
	else
		correct()
	end
end

# ╔═╡ 5dc94031-f762-4475-a087-81890c7503e6
if ready(x_adj, x_grid)
	let
		cr = (0, maximum(abs, img))
		f = Figure(size=(1100, 380))
		panel!(f[1, 1], abs.(reshape(scale_to_ref(x_adj), Nx, Ny)); title="Eᴴ y (no DCF): error $(round(100img_err(scale_to_ref(x_adj)), digits=1)) %", colorrange=cr)
		panel!(f[1, 2], abs.(reshape(scale_to_ref(x_grid), Nx, Ny)); title="Eᴴ W y (gridding): error $(round(100img_err(scale_to_ref(x_grid)), digits=1)) %", colorrange=cr)
		panel!(f[1, 3], abs.(img); title="reference", colorrange=cr)
		Label(f[2, 1:3], "(the adjoint images are scaled to the reference to compare them)", fontsize=12)
		f
	end
else
	md"⏳ Complete `x_adj` and `x_grid`."
end

# ╔═╡ 023e77a4-a732-4866-8ed5-ad8e5c2fb1be
md"""
## 8.5 Radial CG-SENSE

**Exercise** — Run the CG of section 7 on the radial data, **without** and **with** the density compensation (operator `Wsqrt * E_rad`, data `Wsqrt * y_rad`). Use `callback` to record the error at each iteration (`img_err(x)`, as in section 7.2).
"""

# ╔═╡ 8afbc939-458f-4805-a95c-cf4134edc051
md"""
Number of CG iterations : $(@bind n_iter_rad Slider(1:40, default=5, show_value=true))
"""

# ╔═╡ f078a7a5-50ea-482b-b680-a6f66d71deb9
begin
	errs_noW = Float64[]
	x_rad_noW = missing      # 👉 CG without density compensation (keep only the image)

	errs_W = Float64[]
	x_rad_W = missing        # 👉 CG with √W
end;

# ╔═╡ 775daf9c-84f5-458e-a6d2-7c9c55e6da24
solution_folded(md"""
```julia
begin
	errs_noW = Float64[]
	x_rad_noW, _ = cg(E_rad, y_rad; iters=n_iter_rad, callback=x -> push!(errs_noW, img_err(x)))

	errs_W = Float64[]
	x_rad_W, _ = cg(Wsqrt * E_rad, Wsqrt * y_rad; iters=n_iter_rad, callback=x -> push!(errs_W, img_err(x)))
end;
```
""")

# ╔═╡ d5b59156-8166-4a98-9ea4-7737cabe4312
let
	if !ready(x_rad_noW, x_rad_W)
		still_missing()
	else
		ref_W, _ = cg(WeightingOp(ComplexF64; weights=ComplexF64.(sqrt.(dcf)), rep=Nc) * E_rad_reference,
			repeat(sqrt.(dcf), Nc) .* y_rad; iters=n_iter_rad)
		if rel_err(x_rad_W, ref_W) < 1e-6
			correct(md"Your weighted radial CG-SENSE is identical to the reference.")
		else
			keep_working(md"The weighted reconstruction differs from the reference: use `Wsqrt * E_rad` and `Wsqrt * y_rad`.")
		end
	end
end

# ╔═╡ 726e7a07-9f5e-4065-8088-cd81158f3734
if ready(x_rad_noW, x_rad_W)
	let
		# error curves over 40 iterations (computed once with the reference operator)
		cr = (0, maximum(abs, img))
		f = Figure(size=(1300, 700))
		panel!(f[1, 1], abs.(reshape(scale_to_ref(x_grid), Nx, Ny)); title="gridding Eᴴ W y", colorrange=cr)
		panel!(f[1, 2], abs.(reshape(x_rad_noW, Nx, Ny)); title="CG without DCF, $(n_iter_rad) it. ($(round(100errs_noW[end], digits=1)) %)", colorrange=cr)
		panel!(f[1, 3], abs.(reshape(x_rad_W, Nx, Ny)); title="CG with √W, $(n_iter_rad) it. ($(round(100errs_W[end], digits=1)) %)", colorrange=cr)
		panel!(f[1, 4], abs.(img); title="reference", colorrange=cr)
		ax = Axis(f[2, 1:4], xlabel="iteration", ylabel="error vs reference (%)", title="Error vs iterations ($(n_spokes) spokes): dashed = 40 iterations, dots = your run")
		lines!(ax, 1:40, 100 .* radial_curves.noW, color=:steelblue, linestyle=:dash, label="without DCF")
		lines!(ax, 1:40, 100 .* radial_curves.W, color=:firebrick, linestyle=:dash, label="with √W")
		scatter!(ax, 1:length(errs_noW), 100 .* errs_noW, color=:steelblue)
		scatter!(ax, 1:length(errs_W), 100 .* errs_W, color=:firebrick)
		axislegend(ax)
		rowsize!(f.layout, 2, Relative(0.4))
		f
	end
end

# ╔═╡ 29e65c58-c105-41b4-abed-001017a136c4
md"""
**Q6** Compare the reconstructions with and without density compensation.

1. Why is the CG with ``W^{1/2}`` much better after a few iterations?
2. Why does its error increase again after more iterations, while the CG without DCF keeps improving slowly? What would you do in practice?
3. Change the number of spokes: how does the error depend on it?
""" |> question

# ╔═╡ 927cef0f-8565-4eae-bf16-915201311667
answer_folded(md"""
**Q6**
1. Without DCF, ``E^HE`` is dominated by the over-sampled center of k-space: the CG first reconstructs the low frequencies and needs many iterations to recover the edges (blurred image after a few iterations). With ``W^{1/2}``, ``E^HWE`` is close to the identity (``E^HWE \approx I`` for a well-sampled radial trajectory): all the spatial frequencies converge at the same speed. The DCF acts as a **preconditioner**.
2. The weighted problem is **not the same** least-squares problem: it gives more weight to the outer samples, which are sparse and dominated by **noise**. After the first iterations, the CG fits this noise and the error increases again (semi-convergence). Without DCF, the CG converges slowly towards the unweighted solution, which is less noisy. In practice: use the DCF as a preconditioner and **stop early** (a few iterations), or add a regularization (``\lambda``, or compressed sensing), or use the DCF only in the preconditioner of the CG (and not in the cost function).
3. Fewer spokes → stronger undersampling (streaks in the gridding image) and higher error; the coil sensitivities remove a large part of the streaks in the CG-SENSE reconstruction. The radial trajectory never samples the corners of the Cartesian k-space: even with many spokes, the error does not go to 0 compared to the Cartesian reference.
""")

# ╔═╡ 77d8533e-56a6-42de-a9d5-4e2eca6ad911
md"""
# 9. Summary

* An acquisition is a **linear operator** ``E = P\,F\,S`` from the image to the raw data. Each block is an operator built from a forward and an adjoint function (`LinearOperator`), without storing any matrix.
* MRIReco.jl provides the blocks: `FFTOp` (``F_1``), `DiagOp` (one block per coil), `SensitivityOp` (``S``), `SamplingOp` (``P``), `NFFTOp` (non-Cartesian), `WeightingOp` (weights); they are composed with `*`.
* Always **test** an operator: sizes, comparison with a direct computation, adjoint test ``\langle A\mathbf{x}, \mathbf{y}\rangle = \langle \mathbf{x}, A^H\mathbf{y}\rangle``.
* The reconstruction is the solution of a least-squares problem: the conjugate gradient only needs ``E`` and ``E^H``. Changing the acquisition (another mask, a radial trajectory, field-map correction...) only changes the operator, not the solver.
* The density compensation is applied **once** in the adjoint (gridding) and as ``W^{1/2}`` on both sides in the iterative reconstruction.
* In practice, MRIReco.jl builds ``E`` from the raw data and the trajectory (`encodingOp`) and solves the problem with the solvers of RegularizedLeastSquares.jl (`reconstruction(acqData, params)`).
"""

# ╔═╡ e74c70f4-cfe5-40ed-ab6a-d15ed98618f0
md"""
# Helper functions
"""

# ╔═╡ b66aafd6-abf7-4c14-8731-72b1e5e13171
begin
	"Centered 2D inverse FFT along dimensions 1 and 2 : k-space → image"
	ifft2c(k) = fftshift(ifft(ifftshift(k, (1, 2)), (1, 2)), (1, 2))

	"Centered 2D FFT along dimensions 1 and 2 : image → k-space"
	fft2c(x) = fftshift(fft(ifftshift(x, (1, 2)), (1, 2)), (1, 2))

	"Relative error ‖a − b‖ / ‖b‖"
	rel_err(a, b) = norm(a .- b) / norm(b)

	"true if none of the arguments is `missing`"
	ready(args...) = !any(ismissing, args)

	"Display a matrix without axes"
	function panel!(gp, A; title="", colormap=:grays, colorrange=extrema(A))
		ax = Axis(gp; title, aspect=DataAspect(), titlesize=13)
		hidedecorations!(ax)
		heatmap!(ax, A; colormap, colorrange)
		return ax
	end
end

# ╔═╡ 75c695cd-0282-407d-a8bb-76d4765e3e64
begin
	"pixels encoded by the coils (where the maps are not zero)"
	obj_mask = vec(sum(abs2.(maps_8ch), dims=3)) .> 0

	"Relative error (in the object) of an image vector compared to the reference"
	img_err(v) = norm((v .- x_ref)[obj_mask]) / norm(x_ref[obj_mask])

	"Image scaled (least squares) to the reference, to compare adjoint reconstructions"
	scale_to_ref(v) = v .* (dot(v[obj_mask], x_ref[obj_mask]) / dot(v[obj_mask], v[obj_mask]))
end

# ╔═╡ 12fbcf7c-8c62-46e4-b3b5-84b1a6eecd0f
begin
	"Random selection of k-space lines (acceleration `R`) with `ncenter` central lines"
	function random_lines(Ny; R=4, ncenter=16, seed=1)
		c = Ny ÷ 2 + 1
		acquired = falses(Ny)
		acquired[c-ncenter÷2:c+ncenter÷2-1] .= true
		others = shuffle(MersenneTwister(seed), findall(!, acquired))
		acquired[others[1:max(0, round(Int, Ny / R) - ncenter)]] .= true
		return acquired
	end

	"""
		poisson_mask(N; R=4, ncenter=(16, 16), α=2.0, seed=1)

	Variable-density Poisson-disc mask of size `N` with a fully sampled center of `ncenter` samples.
	"""
	function poisson_mask(N; R=4, ncenter=(16, 16), α=2.0, seed=1)
		kx = ((1:N[1]) .- (N[1] ÷ 2 + 1)) ./ (N[1] / 2)
		ky = ((1:N[2]) .- (N[2] ÷ 2 + 1)) ./ (N[2] / 2)
		kr = sqrt.(kx .^ 2 .+ (ky .^ 2)') ./ sqrt(2)
		c = N .÷ 2 .+ 1
		function draw(r0)
			M = falses(N)
			w = ceil(Int, r0 * (1 + α))
			for li in randperm(MersenneTwister(seed), prod(N))
				i, j = Tuple(CartesianIndices(N)[li])
				r = r0 * (1 + α * kr[i, j])
				ok = true
				for di in -w:w, dj in -w:w
					ii, jj = i + di, j + dj
					if 1 <= ii <= N[1] && 1 <= jj <= N[2] && M[ii, jj] && di^2 + dj^2 < r^2
						ok = false
						break
					end
				end
				ok && (M[i, j] = true)
			end
			M[c[1]-ncenter[1]÷2:c[1]+ncenter[1]÷2-1, c[2]-ncenter[2]÷2:c[2]+ncenter[2]÷2-1] .= true
			return M
		end
		lo, hi = 0.3, 10.0
		for _ in 1:20
			mid = (lo + hi) / 2
			prod(N) / count(draw(mid)) > R ? (hi = mid) : (lo = mid)
		end
		return draw((lo + hi) / 2)
	end

	"Sampling mask (Nx × Ny) : `kind` = \"regular\", \"random\" or \"poisson\""
	function make_mask(kind, R)
		c = Ny ÷ 2 + 1
		if kind == "regular"
			lines = [mod(j - c, R) == 0 for j in 1:Ny]
			lines[c-8:c+7] .= true                           # 16 ACS lines
			return repeat(lines', Nx, 1)
		elseif kind == "random"
			return repeat(random_lines(Ny; R)', Nx, 1)
		else
			return poisson_mask((Nx, Ny); R)
		end
	end
end

# ╔═╡ 4a774fe3-23e9-48d2-9e7c-4161e55fd58d
"""
	pipeline_figure(x, Sx, FSx, PFSx; title)

Figure of the encoding pipeline : image → coil images → coil k-spaces → undersampled k-spaces.
"""
function pipeline_figure(x, Sx, FSx, PFSx; title="")
	f = Figure(size=(1250, 760))
	Label(f[0, 1:10], title, fontsize=18, font=:bold)
	kref = log10(maximum(abs, FSx))
	nc = size(Sx, 3)
	# image : column 1, rows 2 to 5
	Label(f[1, 1], "x : image\n$(size(x, 1)) × $(size(x, 2)) = $(length(x))", fontsize=14)
	ax = Axis(f[2:5, 1], aspect=DataAspect()); hidedecorations!(ax)
	heatmap!(ax, abs.(x), colormap=:grays)
	# arrows
	for (col, txt) in ((2, "S\n⟶"), (5, "F\n⟶"), (8, "P\n⟶"))
		Label(f[2:5, col], txt, fontsize=34, font=:bold, color=:firebrick)
	end
	# galleries of the coils : 2 columns × 4 rows
	stages = ((3, Sx, "S x : coil images\n$(length(Sx)) values", false),
		(6, FSx, "F S x : coil k-spaces\n$(length(FSx)) values", true),
		(9, PFSx, "P F S x : acquired samples\nM = $(count(!iszero, PFSx)) values", true))
	for (c0, A, name, isk) in stages
		Label(f[1, c0:c0+1], name, fontsize=14)
		for l in 1:nc
			ax = Axis(f[(l-1)÷2+2, c0+(l-1)%2], aspect=DataAspect())
			hidedecorations!(ax)
			if isk
				heatmap!(ax, log10.(abs.(A[:, :, l]) .+ eps()), colormap=:inferno, colorrange=(kref - 4, kref))
			else
				heatmap!(ax, abs.(A[:, :, l]), colormap=:grays, colorrange=(0, maximum(abs, A)))
			end
		end
	end
	for col in (2, 5, 8)
		colsize!(f.layout, col, Fixed(60))
	end
	rowgap!(f.layout, 4)
	colgap!(f.layout, 4)
	f
end

# ╔═╡ d814426e-d004-42e7-b179-76458e5c1536
begin
	"Radial trajectory : `n_spokes` spokes of `Nread` samples over 180°, in cycles/pixel (k_max = 0.5)"
	function radial_nodes(n_spokes, Nread)
		r = ((0:Nread-1) .- Nread ÷ 2) ./ Nread
		θ = π .* (0:n_spokes-1) ./ n_spokes
		return permutedims(hcat(vec(r .* cos.(θ)'), vec(r .* sin.(θ)')))
	end

	"""
		radial_data(n_spokes)

	Radial dataset simulated from the fully sampled coil images : trajectory `nodes` (2 × M1),
	data `y_rad` (M1·Nc, coil after coil) and ramp density compensation `dcf` (M1, maximum 1).
	"""
	function radial_data(n_spokes)
		Nread = max(Nx, Ny)
		nodes = radial_nodes(n_spokes, Nread)
		Nop = NFFTOp(ComplexF64; shape=(Nx, Ny), nodes=nodes)
		y = DiagOp(Nop, Nc) * vec(img_8ch)
		r = ((0:Nread-1) .- Nread ÷ 2) ./ Nread
		dcf = vec(max.(abs.(r), 1 / (4Nread)) .* ones(n_spokes)')
		return nodes, y, dcf ./ maximum(dcf)
	end
end

# ╔═╡ 6d7d266b-1514-496d-82fc-7e14f26421d0
begin
	# Reference operators built "by hand" (functions + LinearOperator), used to validate the reconstructions
	E_reference = let
		m = repeat(mask, 1, 1, Nc)
		fwd(v) = (fft2c(maps_8ch .* reshape(v, Nx, Ny)) ./ sqrt(Npix))[m]
		function adj(w)
			k = zeros(ComplexF64, Nx, Ny, Nc)
			k[m] .= w
			return vec(sum(conj.(maps_8ch) .* ifft2c(k), dims=3)) .* sqrt(Npix)
		end
		LinearOperator(ComplexF64, count(m), Npix, false, false,
			(res, v) -> (res .= fwd(v)), nothing, (res, w) -> (res .= adj(w)))
	end
	y_reference = kspace_8ch[repeat(mask, 1, 1, Nc)] ./ sqrt(Npix)
end;

# ╔═╡ 31fd2ca8-e134-41e1-b1b7-21a3eb7370ed
E_rad_reference = DiagOp(NFFTOp(ComplexF64; shape=(Nx, Ny), nodes=nodes), Nc) * SensitivityOp(reshape(maps_8ch, Nx, Ny, 1, Nc));

# ╔═╡ 577cc3d1-097c-486a-ad2d-23141f7b634f
radial_curves = let
	# error of the radial CG with and without DCF, over 40 iterations (reference curves)
	eW, enoW = Float64[], Float64[]
	Wh = WeightingOp(ComplexF64; weights=ComplexF64.(sqrt.(dcf)), rep=Nc)
	cg(E_rad_reference, y_rad; iters=40, callback=x -> push!(enoW, img_err(x)))
	cg(Wh * E_rad_reference, Wh * y_rad; iters=40, callback=x -> push!(eW, img_err(x)))
	(noW=enoW, W=eW)
end;

# ╔═╡ d675fa3a-aafd-4814-b638-3d7276c980fa
begin
	hint(text) = Markdown.MD(Markdown.Admonition("hint", "Hint", [text]))
	question(text) = Markdown.MD(Markdown.Admonition("danger", "Question", [text]))
	solution_folded(text) = @htl("""
	<details class="admonition info" style="background-color: #e3f2fd !important; border-left-color: #1565c0 !important; display: block; margin: 1em 0; padding: 0; border-left-style: solid; border-left-width: .4rem; border-radius: .2rem; box-shadow: 0 .2rem .5rem rgba(0,0,0,.05), 0 0 .05rem rgba(0,0,0,.1); overflow: hidden;">
	  <summary class="admonition-title" style="cursor: pointer; font-weight: bold; padding: .6rem 1rem .6rem 2rem; background-color: rgba(21, 101, 192, 0.1); color: #0d47a1; border-bottom: 1px solid rgba(21, 101, 192, 0.1); user-select: none;">
	    Solution
	  </summary>
	  <div class="admonition-content" style="padding: 1rem;">
	    $text
	  </div>
	</details>
	""")
	answer_folded(text) = @htl("""
	<details class="admonition info" style="background-color: #f1f8e9 !important; border-left-color: #2e7d32 !important; display: block; margin: 1em 0; padding: 0; border-left-style: solid; border-left-width: .4rem; border-radius: .2rem; box-shadow: 0 .2rem .5rem rgba(0,0,0,.05), 0 0 .05rem rgba(0,0,0,.1); overflow: hidden;">
	  <summary class="admonition-title" style="cursor: pointer; font-weight: bold; padding: .6rem 1rem .6rem 2rem; background-color: rgba(46, 125, 50, 0.1); color: #1b5e20; border-bottom: 1px solid rgba(46, 125, 50, 0.1); user-select: none;">
	    Answer
	  </summary>
	  <div class="admonition-content" style="padding: 1rem;">
	    $text
	  </div>
	</details>
	""")
end

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
CairoMakie = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
FFTW = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
HypertextLiteral = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
MAT = "23992714-dd62-5051-b70f-ba57cb901cac"
MRIReco = "bdf86e05-2d2b-5731-a332-f3fe1f9e047f"
PlutoTeachingTools = "661c6b06-c737-4d37-b85c-46df65de6f69"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.12.5"
manifest_format = "2.0"
project_hash = "662fec0cf6c679cb8c7fe52c6a6a65f1a67d4a94"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"
weakdeps = ["ChainRulesCore", "Test"]

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

[[deps.AbstractNFFTs]]
deps = ["LinearAlgebra", "Printf", "Requires", "ScopedValues"]
git-tree-sha1 = "27aa55535187ed2e62aff2883399a443944d0f55"
uuid = "7f219486-4aa7-41d6-80a7-e08ef20ceed7"
version = "0.9.1"
weakdeps = ["ChainRulesCore"]

    [deps.AbstractNFFTs.extensions]
    AbstractNFFTsChainRulesCoreExt = "ChainRulesCore"

[[deps.AbstractPlutoDingetjes]]
git-tree-sha1 = "e71ee7b4aa06b045259a7d6101e1cb45ad140bce"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.4.1"

[[deps.AbstractTrees]]
git-tree-sha1 = "2d9c9a55f9c93e8887ad391fbae72f8ef55e1177"
uuid = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
version = "0.4.5"

[[deps.Accessors]]
deps = ["CompositionsBase", "ConstructionBase", "Dates", "InverseFunctions", "MacroTools"]
git-tree-sha1 = "8c0bc12397dabf5d2dfc4b5763ec463854cc44d3"
uuid = "7d9f7c33-5ae7-4f3b-8dc6-eff91059b697"
version = "0.1.46"

    [deps.Accessors.extensions]
    AxisKeysExt = "AxisKeys"
    IntervalSetsExt = "IntervalSets"
    LinearAlgebraExt = "LinearAlgebra"
    StaticArraysExt = "StaticArrays"
    StructArraysExt = "StructArrays"
    TestExt = "Test"
    UnitfulExt = "Unitful"

    [deps.Accessors.weakdeps]
    AxisKeys = "94b1ba4f-4ee9-5380-92f1-94cde586c3c5"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.Adapt]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "43b7434f232470bc07c45b4807d6ff44a27a827c"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.8.1"
weakdeps = ["SparseArrays", "StaticArrays"]

    [deps.Adapt.extensions]
    AdaptSparseArraysExt = "SparseArrays"
    AdaptStaticArraysExt = "StaticArrays"

[[deps.AdaptiveArrayPools]]
deps = ["Preferences", "Printf", "Random"]
git-tree-sha1 = "86d0ae34bc46373170064ef33c12a303994ab736"
uuid = "4f381ef7-9af0-4cbe-99d4-cf36d7b0f233"
version = "0.3.12"

    [deps.AdaptiveArrayPools.extensions]
    AdaptiveArrayPoolsCUDAExt = "CUDA"
    AdaptiveArrayPoolsMetalExt = "Metal"

    [deps.AdaptiveArrayPools.weakdeps]
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"

[[deps.AdaptivePredicates]]
git-tree-sha1 = "7e651ea8d262d2d74ce75fdf47c4d63c07dba7a6"
uuid = "35492f91-a3bd-45ad-95db-fcad7dcfedb7"
version = "1.2.0"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.Animations]]
deps = ["Colors"]
git-tree-sha1 = "e092fa223bf66a3c41f9c022bd074d916dc303e7"
uuid = "27a7e980-b3e6-11e9-2bcd-0b925532e340"
version = "0.4.2"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.ArrayInterface]]
deps = ["Adapt", "LinearAlgebra"]
git-tree-sha1 = "9b025f0bb87251c579ae2635fb300ee47c4befa4"
uuid = "4fba245c-0d91-5ea0-9b3e-6abc04ee57a9"
version = "7.31.0"

    [deps.ArrayInterface.extensions]
    ArrayInterfaceAMDGPUExt = "AMDGPU"
    ArrayInterfaceBandedMatricesExt = "BandedMatrices"
    ArrayInterfaceBlockBandedMatricesExt = "BlockBandedMatrices"
    ArrayInterfaceCUDAExt = "CUDA"
    ArrayInterfaceCUDSSExt = ["CUDSS", "CUDA"]
    ArrayInterfaceChainRulesCoreExt = "ChainRulesCore"
    ArrayInterfaceChainRulesExt = "ChainRules"
    ArrayInterfaceFillArraysExt = "FillArrays"
    ArrayInterfaceForwardDiffExt = "ForwardDiff"
    ArrayInterfaceGPUArraysCoreExt = "GPUArraysCore"
    ArrayInterfaceGPUArraysCoreTrackerExt = ["GPUArraysCore", "Tracker"]
    ArrayInterfaceMetalExt = "Metal"
    ArrayInterfaceReverseDiffExt = "ReverseDiff"
    ArrayInterfaceSparseArraysExt = "SparseArrays"
    ArrayInterfaceStaticArraysCoreExt = "StaticArraysCore"
    ArrayInterfaceTrackerExt = "Tracker"
    ArrayInterfaceUnitfulExt = "Unitful"
    FixedSizeArraysExt = "FixedSizeArrays"

    [deps.ArrayInterface.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    BandedMatrices = "aae01518-5342-5314-be14-df237901396f"
    BlockBandedMatrices = "ffab5731-97b5-5995-9138-79e8c1846df0"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    CUDSS = "45b445bb-4962-46a0-9369-b4df9d0f772e"
    ChainRules = "082447d4-558c-5d27-93f4-14fc19e9eca2"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    FillArrays = "1a297f60-69ca-5386-bcde-b61e274b549b"
    FixedSizeArrays = "3821ddf9-e5b5-40d5-8e25-6813ab96b5e2"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArraysCore = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Automa]]
deps = ["PrecompileTools", "TranscodingStreams"]
git-tree-sha1 = "94eab0b3ccdcac361188cc661daf69d4433c1818"
uuid = "67c07d97-cdcb-5c2c-af73-a7f9c32a568b"
version = "1.2.0"

[[deps.AxisAlgorithms]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "WoodburyMatrices"]
git-tree-sha1 = "01b8ccb13d68535d73d2b0c23e39bd23155fb712"
uuid = "13072b0f-2c55-5437-9ae7-d433b7a33950"
version = "1.1.0"

[[deps.AxisArrays]]
deps = ["Dates", "IntervalSets", "IterTools", "RangeArrays"]
git-tree-sha1 = "4126b08903b777c88edf1754288144a0492c05ad"
uuid = "39de3d68-74b9-583c-8d2d-e117c070f3a9"
version = "0.4.8"

[[deps.BangBang]]
deps = ["Accessors", "ConstructionBase", "InitialValues", "LinearAlgebra"]
git-tree-sha1 = "cceb62468025be98d42a5dc581b163c20896b040"
uuid = "198e06fe-97b7-11e9-32a5-e1d131e6ad66"
version = "0.4.9"

    [deps.BangBang.extensions]
    BangBangChainRulesCoreExt = "ChainRulesCore"
    BangBangDataFramesExt = "DataFrames"
    BangBangStaticArraysExt = "StaticArrays"
    BangBangStructArraysExt = "StructArrays"
    BangBangTablesExt = "Tables"
    BangBangTypedTablesExt = "TypedTables"

    [deps.BangBang.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
    TypedTables = "9d95f2ec-7b3d-5a63-8d20-e2491e220bb9"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.BaseDirs]]
git-tree-sha1 = "8c290a1b223deaeea9aea44b235d24546da8eb98"
uuid = "18cc8868-cbac-4acf-b575-c8ff214dc66f"
version = "1.4.0"

[[deps.BasicInterpolators]]
deps = ["LinearAlgebra", "Memoize", "Random"]
git-tree-sha1 = "3f7be532673fc4a22825e7884e9e0e876236b12a"
uuid = "26cce99e-4866-4b6d-ab74-862489e035e0"
version = "0.7.1"

[[deps.Bessels]]
git-tree-sha1 = "4435559dc39793d53a9e3d278e185e920b4619ef"
uuid = "0e736298-9ec6-45e8-9647-e4fc86a2fe38"
version = "0.2.8"

[[deps.BitTwiddlingConvenienceFunctions]]
deps = ["Static"]
git-tree-sha1 = "f21cfd4950cb9f0587d5067e69405ad2acd27b87"
uuid = "62783981-4cbd-42fc-bca8-16325de8dc4b"
version = "0.1.6"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "LazyJLLWrappers", "Libdl"]
git-tree-sha1 = "4d0b66ab0ba8ed6fccfd82631775b22fc1f6823a"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.10"

[[deps.CEnum]]
git-tree-sha1 = "389ad5c84de1ae7cf0e28e381131c98ea87d54fc"
uuid = "fa961155-64e5-5f13-b03f-caf6b980ea82"
version = "0.5.0"

[[deps.CPUSummary]]
deps = ["CpuId", "IfElse", "PrecompileTools", "Preferences", "Static"]
git-tree-sha1 = "f3a21d7fc84ba618a779d1ed2fcca2e682865bab"
uuid = "2a0fbf3d-bb9c-48f3-b0a9-814d99fd7ab9"
version = "0.2.7"

[[deps.CRC32c]]
uuid = "8bf52ea8-c179-5cab-976a-9e18b702a9bc"
version = "1.11.0"

[[deps.CRlibm]]
deps = ["CRlibm_jll"]
git-tree-sha1 = "1472c64b9dc55740edd9c4a4fa466c40babccfba"
uuid = "96374032-68de-5a5b-8d9e-752f78720389"
version = "1.2.0"

[[deps.CRlibm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "47c2237c07bf37534f620515e28cc6cf021e6913"
uuid = "4e9b3aee-d8a1-5a3d-ad8b-7d824db253f0"
version = "1.0.3+0"

[[deps.Cairo]]
deps = ["Cairo_jll", "Colors", "Glib_jll", "Graphics", "Libdl", "Pango_jll"]
git-tree-sha1 = "71aa551c5c33f1a4415867fe06b7844faadb0ae9"
uuid = "159f3aea-2a34-519c-b102-8c37f9878175"
version = "1.1.1"

[[deps.CairoMakie]]
deps = ["CRC32c", "Cairo", "Cairo_jll", "Colors", "FileIO", "FreeType", "FreeType2_jll", "GeometryBasics", "LinearAlgebra", "Makie", "PrecompileTools"]
git-tree-sha1 = "2d9e0c818e6e5af309192a5b3638c8848c7119b5"
uuid = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
version = "0.15.17"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "0cfb779e24fdced77a05df1dbe99200821a9f563"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.8+1"

[[deps.ChainRulesCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "030ee8cc3fefa2ce97061a469bc15154c45e93a4"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.10"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.ChunkSplitters]]
git-tree-sha1 = "1c52c8e2673edc030191177ff1aee42d25149acb"
uuid = "ae650224-84b6-46f8-82ea-d812ca08434e"
version = "3.2.0"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "970758a3d591a2a5c2a907c53f2e2f8c1b1d3537"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.9"

[[deps.CodecZstd]]
deps = ["TranscodingStreams", "Zstd_jll"]
git-tree-sha1 = "da54a6cd93c54950c15adf1d336cfd7d71f51a56"
uuid = "6b39b394-51ab-5f42-8807-6242bab2b4c2"
version = "0.8.7"

[[deps.ColorBrewer]]
deps = ["Colors", "JSON"]
git-tree-sha1 = "07da79661b919001e6863b81fc572497daa58349"
uuid = "a2cac450-b92f-5266-8821-25eda20663c8"
version = "0.4.2"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "060adaf7a5c2e14bca025edf0eea0206ffdebd87"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.32.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "af523e59de94de05b9b367a2ca4d63233aacd222"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.5"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "1b26bfe1e23b0fbf350ef5e37a8608caeeafd9de"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.3"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Reexport"]
git-tree-sha1 = "0737a3e59f9d94957f5b177fa2ca40901636b85b"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.4"

[[deps.CommonSolve]]
deps = ["PrecompileTools"]
git-tree-sha1 = "6c389fa857f6ca5a95474b52a52023fd77f24cb7"
uuid = "38540f10-b2f7-11e9-35d8-d573e4eb0ff2"
version = "0.2.14"

[[deps.CommonWorldInvalidations]]
deps = ["PrecompileTools"]
git-tree-sha1 = "7c4ea0adfb7238bf4678aa36325863fab6163f6f"
uuid = "f70d9fcc-98c5-4d4a-abd7-e4cdeebd8ca8"
version = "1.2.2"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.3.0+1"

[[deps.CompositionsBase]]
git-tree-sha1 = "802bb88cd69dfd1509f6670416bd4434015693ad"
uuid = "a33af91c-f02d-484b-be07-31d278c5ca2b"
version = "0.1.2"
weakdeps = ["InverseFunctions"]

    [deps.CompositionsBase.extensions]
    CompositionsBaseInverseFunctionsExt = "InverseFunctions"

[[deps.ComputePipeline]]
deps = ["Observables", "Preferences"]
git-tree-sha1 = "b56df0c58a9d37b4a926f84f3f4f283a5987680e"
uuid = "95dc2771-c249-4cd0-9c9f-1f3b4330693c"
version = "0.1.9"

[[deps.ConstructionBase]]
git-tree-sha1 = "b1bc10667320dd5367aff450a992c951ea38fbbc"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.1"
weakdeps = ["IntervalSets", "LinearAlgebra", "StaticArrays"]

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.CoreMath]]
deps = ["CoreMath_jll"]
git-tree-sha1 = "8c0480f92b1b1796239156a1b9b1bfb1b39499b4"
uuid = "b7a15901-be09-4a0e-87d2-2e66b0e09b5a"
version = "0.1.0"

[[deps.CoreMath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a692a4c1dc59a4b8bc0b6403876eb3250fde2bc3"
uuid = "a38c48d9-6df1-5ac9-9223-b6ada3b5572b"
version = "0.1.0+0"

[[deps.CpuId]]
deps = ["Markdown", "PrecompileTools"]
git-tree-sha1 = "5dbd5150b96f29553fc3b553c6bfb0eadf7ac204"
uuid = "adafc99b-e345-5852-983c-f28acb93d879"
version = "0.3.3"

[[deps.Crayons]]
git-tree-sha1 = "54b76cbb40d9a0f5368c880725b2f141da77c94f"
uuid = "a8cc5b0e-0ffa-5ad4-8c14-923d3ee1735f"
version = "4.2.0"

[[deps.DSP]]
deps = ["Bessels", "FFTW", "IterTools", "LinearAlgebra", "Polynomials", "Random", "Reexport", "SpecialFunctions", "Statistics"]
git-tree-sha1 = "dd73b345b24e52d7b57550b69113261ef2d79c92"
uuid = "717857b8-e6f2-59f4-9121-6e50c889abd2"
version = "0.8.7"
weakdeps = ["OffsetArrays"]

    [deps.DSP.extensions]
    OffsetArraysExt = "OffsetArrays"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "50fc132ca085b05b7e09fe54447adc179c96df41"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.7"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.DelaunayTriangulation]]
deps = ["AdaptivePredicates", "EnumX", "ExactPredicates", "Random"]
git-tree-sha1 = "e1e28f37cbdca4b594ad86ecfe2ee8f25796ebff"
uuid = "927a84f5-c5f4-47a5-9785-b46e178433df"
version = "1.7.0"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"
version = "1.11.0"

[[deps.Distributions]]
deps = ["AliasTables", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "Roots", "SpecialFunctions", "Statistics", "StatsAPI", "StatsBase", "StatsFuns"]
git-tree-sha1 = "ab2651d60613fd4d0f0a2fdf8ce25a6c832762be"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.136"

    [deps.Distributions.extensions]
    DistributionsChainRulesCoreExt = "ChainRulesCore"
    DistributionsDensityInterfaceExt = "DensityInterface"
    DistributionsSparseConnectivityTracerExt = "SparseConnectivityTracer"
    DistributionsTestExt = "Test"

    [deps.Distributions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DensityInterface = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
    SparseConnectivityTracer = "9f842d2f-2579-4b1d-911e-f412cf18a3f5"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.DocStringExtensions]]
git-tree-sha1 = "38ef52f18cbdfa783ec6c25acc23fb1e8525ec16"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.10.2"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.EarCut_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e3290f2d49e661fbd94046d7e3726ffcb2d41053"
uuid = "5ae413db-bbd1-5e63-b57d-d24a61df00f5"
version = "2.2.4+0"

[[deps.EnumX]]
git-tree-sha1 = "c49898e8438c828577f04b92fc9368c388ac783c"
uuid = "4e289a0a-7415-4d19-859d-a7e5c4648b56"
version = "1.0.7"

[[deps.ExactPredicates]]
deps = ["IntervalArithmetic", "Random", "StaticArrays"]
git-tree-sha1 = "83231673ea4d3d6008ac74dc5079e77ab2209d8f"
uuid = "429591f6-91af-11e9-00e2-59fbe8cec110"
version = "2.2.9"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "30fbbf8fb9d4e5d3264b4eb10c04f8a9ebaf9381"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.11.0+0"

[[deps.ExprTools]]
git-tree-sha1 = "d2e49e7efd29719d6f28b891b0e0e159daa9d2b4"
uuid = "e2ba6199-217a-4e67-a87a-7c52f15ade04"
version = "0.1.11"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libva_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "0e882760626767d5406472c645751551a8bb34fd"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "9.1.0+0"

[[deps.FFTA]]
deps = ["AbstractFFTs", "DocStringExtensions", "LinearAlgebra", "MuladdMacro", "Primes", "Random", "Reexport"]
git-tree-sha1 = "f4d904e7ff5aadd8e7fe9ab8544a0a295dfa8904"
uuid = "b86e33f2-c0db-4aa1-a6e0-ab43e668529e"
version = "0.3.3"

[[deps.FFTW]]
deps = ["AbstractFFTs", "FFTW_jll", "Libdl", "LinearAlgebra", "MKL_jll", "Preferences", "Reexport"]
git-tree-sha1 = "97f08406df914023af55ade2f843c39e99c5d969"
uuid = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
version = "1.10.0"

[[deps.FFTW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6866aec60ef98e3164cd8d6855225684207e9dff"
uuid = "f5851436-0d7a-5f13-b9de-f02708fd171a"
version = "3.3.12+0"

[[deps.FastClosures]]
git-tree-sha1 = "acebe244d53ee1b461970f8910c235b259e772ef"
uuid = "9aa1b823-49e4-5ca5-8b0f-3971ec8bab6a"
version = "0.3.2"

[[deps.FastInterpolations]]
deps = ["AdaptiveArrayPools", "HelpPlots", "LinearAlgebra", "Preferences", "Printf"]
git-tree-sha1 = "f7bcd496f0a2e4e1174e7e1f667f27fb671fd7df"
uuid = "9ea80cae-fc13-4c00-8066-6eaedb12f34b"
version = "0.4.20"

    [deps.FastInterpolations.extensions]
    FastInterpolationsChainRulesCoreExt = "ChainRulesCore"
    FastInterpolationsColorVectorSpaceExt = ["ColorTypes", "ColorVectorSpace"]
    FastInterpolationsEnzymeExt = "Enzyme"
    FastInterpolationsForwardDiffExt = "ForwardDiff"
    FastInterpolationsRecipesBaseExt = "RecipesBase"
    FastInterpolationsSymbolicsExt = ["Symbolics", "SymbolicUtils"]

    [deps.FastInterpolations.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ColorTypes = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
    ColorVectorSpace = "c3611d14-8923-5661-9e6a-0046d554d3a4"
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    SymbolicUtils = "d1185830-fcd6-423d-90d6-eec64667417b"
    Symbolics = "0c5d862f-8b57-4792-8d23-62f2024744c7"

[[deps.FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "6621fef488e496356c9c9625d0562c12a6070819"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.20.0"

    [deps.FileIO.extensions]
    HTTPExt = "HTTP"

    [deps.FileIO.weakdeps]
    HTTP = "cd3eb016-35fb-5094-929b-558a96fad6f3"

[[deps.FilePaths]]
deps = ["FilePathsBase", "MacroTools", "Reexport"]
git-tree-sha1 = "a1b2fbfe98503f15b665ed45b3d149e5d8895e4c"
uuid = "8fc22ac5-c921-52a6-82fd-178b2807b824"
version = "0.9.0"

    [deps.FilePaths.extensions]
    FilePathsGlobExt = "Glob"
    FilePathsURIParserExt = "URIParser"
    FilePathsURIsExt = "URIs"

    [deps.FilePaths.weakdeps]
    Glob = "c27321d9-0574-5035-807b-f59d2c89b15c"
    URIParser = "30578b45-9adc-5946-b283-645ec420af67"
    URIs = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"

[[deps.FilePathsBase]]
deps = ["Compat", "Dates"]
git-tree-sha1 = "3bab2c5aa25e7840a4b065805c0cdfc01f3068d2"
uuid = "48062228-2e41-5def-b9a4-89aafe57970f"
version = "0.9.24"
weakdeps = ["Mmap", "Test"]

    [deps.FilePathsBase.extensions]
    FilePathsBaseMmapExt = "Mmap"
    FilePathsBaseTestExt = "Test"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "889174c6aef868dc0e5f083dd6d94b4d3b786d7f"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.19.0"
weakdeps = ["PDMats", "SparseArrays", "StaticArrays", "Statistics"]

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStaticArraysExt = "StaticArrays"
    FillArraysStatisticsExt = "Statistics"

[[deps.FixedPointNumbers]]
deps = ["Random", "Statistics"]
git-tree-sha1 = "59af96b98217c6ef4ae0dfe065ac7c20831d1a84"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.6"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "8de1957ed91ce3a9b03882a5759c151929a9aa06"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.18.4+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType]]
deps = ["CEnum", "FreeType2_jll"]
git-tree-sha1 = "907369da0f8e80728ab49c1c7e09327bf0d6d999"
uuid = "b38be410-82b0-50bf-ab77-7b57e271db43"
version = "4.1.1"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "70329abc09b886fd2c5d94ad2d9527639c421e3e"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.14.3+1"

[[deps.FreeTypeAbstraction]]
deps = ["BaseDirs", "ColorVectorSpace", "Colors", "FreeType", "GeometryBasics", "Mmap"]
git-tree-sha1 = "4ebb930ef4a43817991ba35db6317a05e59abd11"
uuid = "663a7486-cb36-511b-a19d-713bb74d65c9"
version = "0.10.8"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e894be022a2eba58463939f1bf1f7f7006f27f52"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.19+0"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"
version = "1.11.0"

[[deps.Gamma]]
deps = ["LogExpFunctions"]
git-tree-sha1 = "462ab5e6578928370f632705e96af82f6c1c09a1"
uuid = "a0844989-3bd2-4988-8bea-c9407ab0941b"
version = "1.2.1"

[[deps.GeometryBasics]]
deps = ["EarCut_jll", "LinearAlgebra", "PrecompileTools", "Random", "StaticArrays"]
git-tree-sha1 = "ec46c5825710fa1a15d468acb2d93cc939a7a5fe"
uuid = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
version = "0.5.13"

    [deps.GeometryBasics.extensions]
    ExtentsExt = "Extents"
    GeometryBasicsGeoInterfaceExt = "GeoInterface"
    IntervalSetsExt = "IntervalSets"

    [deps.GeometryBasics.weakdeps]
    Extents = "411431e0-e8b7-467b-b5e0-f676ba4f2910"
    GeoInterface = "cf35fbd7-0cd7-5166-be24-54bfbe79505f"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"

[[deps.GettextRuntime_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll"]
git-tree-sha1 = "45288942190db7c5f760f59c04495064eedf9340"
uuid = "b0724c58-0f36-5564-988d-3bb0596ebc4a"
version = "0.22.4+0"

[[deps.Ghostscript_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "73190d819f1186be47cf524e91799468d2c24fa1"
uuid = "61579ee1-b43e-5ca0-a5da-69d92c66a64b"
version = "10.8.0+0"

[[deps.Giflib_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a3efbbc027441271444dcd0c0a46f2d119dc4329"
uuid = "59f7168a-df46-5410-90c8-f2779963d0ec"
version = "6.1.3+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "GettextRuntime_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "1638fea231fe18a947dcbf007ce4975ffd2ef3aa"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.90.2+0"

[[deps.Graphics]]
deps = ["Colors", "LinearAlgebra", "NaNMath"]
git-tree-sha1 = "a641238db938fff9b2f60d08ed9030387daf428c"
uuid = "a2bd30eb-e257-5431-a919-1863eab51364"
version = "1.1.3"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "69ffb934a5c5b7e086a0b4fee3427db2556fba6e"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.16+0"

[[deps.GridLayoutBase]]
deps = ["GeometryBasics", "InteractiveUtils", "Observables"]
git-tree-sha1 = "ef70da5e123a06a29e2d6ddff0f09985bc226491"
uuid = "3955a311-db13-416c-9275-1d80ed98e5e9"
version = "0.11.3"

[[deps.HDF5]]
deps = ["Compat", "HDF5DocURLs", "HDF5_jll", "Libdl", "MPIPreferences", "Mmap", "Preferences", "Printf", "Random", "Requires", "UUIDs"]
git-tree-sha1 = "b1fd67f981c94389d9b2a00857320a1236231943"
uuid = "f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f"
version = "0.17.5"

    [deps.HDF5.extensions]
    MPIExt = "MPI"

    [deps.HDF5.weakdeps]
    MPI = "da04e1cc-30fd-572f-bb4f-1f8673147195"

[[deps.HDF5DocURLs]]
git-tree-sha1 = "c6aa0d2423f01c19dd8fcfe03e99f58e27c700fc"
uuid = "0e5da7e1-19d7-4335-8622-7e669b619c15"
version = "1.1.0"

[[deps.HDF5_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LibCURL_jll", "Libdl", "MPIABI_jll", "MPICH_jll", "MPIPreferences", "MPItrampoline_jll", "MicrosoftMPI_jll", "OpenMPI_jll", "OpenSSL_jll", "TOML", "Zlib_jll", "aws_c_s3_jll", "dlfcn_win32_jll", "libaec_jll", "mpif_jll"]
git-tree-sha1 = "50d3523c90f2392334956375d2129a84e3df328b"
uuid = "0234f1f7-429e-5d53-9886-15a909be8d59"
version = "2.3.0+0"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "3373195b17beba7ccc1c82f00db9859e82f74c6b"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "100.15002.0+0"

[[deps.HashArrayMappedTries]]
git-tree-sha1 = "2eaa69a7cab70a52b9687c8bf950a5a93ec895ae"
uuid = "076d061b-32b6-4027-95e0-9a2c6f6d7e74"
version = "0.2.0"

[[deps.HelpPlots]]
git-tree-sha1 = "4b09f61ba5ab9242250855d44cf8747d0d43b981"
uuid = "5880b2e8-ad0a-48c9-bacd-30dc9c1357e0"
version = "1.1.1"

    [deps.HelpPlots.extensions]
    HelpPlotsExt = "Plots"

    [deps.HelpPlots.weakdeps]
    Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"

[[deps.HostCPUFeatures]]
deps = ["BitTwiddlingConvenienceFunctions", "IfElse", "Libdl", "Preferences", "Static"]
git-tree-sha1 = "af9ab7d1f70739a47f03be78771ebda38c3c71bf"
uuid = "3e5b6fbb-0976-4d2c-9146-d79de83f2fb0"
version = "0.1.18"

[[deps.Hwloc_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "XML2_jll", "Xorg_libpciaccess_jll"]
git-tree-sha1 = "932a629d1aaabb9d904f50d105bb3463b49adb1d"
uuid = "e33a78d0-f292-5ffc-b300-72abe9b543c8"
version = "2.16.0+0"

[[deps.HypergeometricFunctions]]
deps = ["Gamma", "LinearAlgebra"]
git-tree-sha1 = "c28dceeadc1c9c699656a3ac9d63f79cfaa17472"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.31"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "d1a86724f81bcd184a38fd284ce183ec067d71a0"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "1.0.0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "0ee181ec08df7d7c911901ea38baf16f755114dc"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "1.0.0"

[[deps.IfElse]]
git-tree-sha1 = "debdd00ffef04665ccbb3e150747a77560e8fad1"
uuid = "615f187c-cbe4-4ef1-ba3b-2fcf58d6d173"
version = "0.1.1"

[[deps.ImageAxes]]
deps = ["AxisArrays", "ImageBase", "ImageCore", "Reexport", "SimpleTraits"]
git-tree-sha1 = "e12629406c6c4442539436581041d372d69c55ba"
uuid = "2803e5a7-5153-5ecf-9a86-9b4c37f5f5ac"
version = "0.6.12"

[[deps.ImageBase]]
deps = ["ImageCore", "Reexport"]
git-tree-sha1 = "eb49b82c172811fd2c86759fa0553a2221feb909"
uuid = "c817782e-172a-44cc-b673-b171935fbb9e"
version = "0.1.7"

[[deps.ImageCore]]
deps = ["ColorVectorSpace", "Colors", "FixedPointNumbers", "MappedArrays", "MosaicViews", "OffsetArrays", "PaddedViews", "PrecompileTools", "Reexport"]
git-tree-sha1 = "8c193230235bbcee22c8066b0374f63b5683c2d3"
uuid = "a09fc81d-aa75-5fe9-8630-4744c3626534"
version = "0.10.5"

[[deps.ImageIO]]
deps = ["FileIO", "IndirectArrays", "JpegTurbo", "LazyModules", "Netpbm", "OpenEXR", "PNGFiles", "QOI", "Sixel", "TiffImages", "UUIDs", "WebP"]
git-tree-sha1 = "f0f005f997dfb8c5fe23920d99458a9619873893"
uuid = "82e4d734-157c-48bb-816b-45c225c6df19"
version = "0.6.10"

[[deps.ImageMetadata]]
deps = ["AxisArrays", "ImageAxes", "ImageBase", "ImageCore"]
git-tree-sha1 = "2a81c3897be6fbcde0802a0ebe6796d0562f63ec"
uuid = "bc367c6b-8a6b-528e-b4bd-a4b897500b49"
version = "0.9.10"

[[deps.Imath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "dcc8d0cd653e55213df9b75ebc6fe4a8d3254c65"
uuid = "905a6f67-0a94-5f89-b386-d35d92009cd1"
version = "3.2.2+0"

[[deps.IndirectArrays]]
git-tree-sha1 = "012e604e1c7458645cb8b436f8fba789a51b257f"
uuid = "9b13fd28-a010-5f03-acff-a1bbcff69959"
version = "1.0.0"

[[deps.Inflate]]
git-tree-sha1 = "d1b1b796e47d94588b3757fe84fbf65a5ec4a80d"
uuid = "d25df0c9-e2be-5dd7-82c8-3ad0b3e990b9"
version = "0.1.5"

[[deps.InitialValues]]
git-tree-sha1 = "4da0f88e9a39111c2fa3add390ab15f3a44f3ca3"
uuid = "22cec73e-a1b8-11e9-2c92-598750a2cf9c"
version = "0.3.1"

[[deps.IntegerMathUtils]]
git-tree-sha1 = "c72458f1962faeb003bf23cbdb75164fe6280906"
uuid = "18e54dd8-cb9d-406c-a71d-865a43cbb235"
version = "0.1.4"

[[deps.IntelOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "LazyArtifacts", "Libdl"]
git-tree-sha1 = "ec1debd61c300961f98064cfb21287613ad7f303"
uuid = "1d5cc7b8-4909-519e-a0f8-d0f5ad9712d0"
version = "2025.2.0+0"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.Interpolations]]
deps = ["Adapt", "AxisAlgorithms", "ChainRulesCore", "LinearAlgebra", "OffsetArrays", "Random", "Ratios", "SharedArrays", "SparseArrays", "StaticArrays", "WoodburyMatrices"]
git-tree-sha1 = "48922d06068130f87e43edef52382e6a94305ae6"
uuid = "a98d9a8b-a2ab-59e6-89dd-64a1c18fca59"
version = "0.16.3"

    [deps.Interpolations.extensions]
    InterpolationsForwardDiffExt = "ForwardDiff"
    InterpolationsUnitfulExt = "Unitful"

    [deps.Interpolations.weakdeps]
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.IntervalArithmetic]]
deps = ["CRlibm", "CoreMath", "MacroTools", "OpenBLASConsistentFPCSR_jll", "Printf", "Random", "RoundingEmulator"]
git-tree-sha1 = "b731f8bd40983d4e2ae6d3e73b6e8fbab272949e"
uuid = "d1acc4aa-44c8-5952-acd4-ba5d80a2a253"
version = "1.0.14"

    [deps.IntervalArithmetic.extensions]
    IntervalArithmeticArblibExt = "Arblib"
    IntervalArithmeticDiffRulesExt = "DiffRules"
    IntervalArithmeticForwardDiffExt = "ForwardDiff"
    IntervalArithmeticIntervalSetsExt = "IntervalSets"
    IntervalArithmeticIrrationalConstantsExt = "IrrationalConstants"
    IntervalArithmeticLinearAlgebraExt = "LinearAlgebra"
    IntervalArithmeticMakieExt = "Makie"
    IntervalArithmeticRecipesBaseExt = "RecipesBase"
    IntervalArithmeticSparseArraysExt = "SparseArrays"

    [deps.IntervalArithmetic.weakdeps]
    Arblib = "fb37089c-8514-4489-9461-98f9c8763369"
    DiffRules = "b552c78f-8df3-52c6-915a-8e097449b14b"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    IrrationalConstants = "92d709cd-6900-40b7-9082-c6be49f344b6"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[[deps.IntervalSets]]
git-tree-sha1 = "0db6aea5b64caa1c47e9fdd27394f0296f05e8bf"
uuid = "8197267c-284f-5f27-9208-e0e47529a953"
version = "0.7.15"
weakdeps = ["Makie", "Random", "RecipesBase", "Statistics"]

    [deps.IntervalSets.extensions]
    IntervalSetsMakieExt = "Makie"
    IntervalSetsRandomExt = "Random"
    IntervalSetsRecipesBaseExt = "RecipesBase"
    IntervalSetsStatisticsExt = "Statistics"

[[deps.InverseFunctions]]
git-tree-sha1 = "5cc6ad3e2bfc75a11eed92632ee341d37f4a4536"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.18"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.IrrationalConstants]]
git-tree-sha1 = "d22e8bdb3f03c300a103ff23c0dd5a654c6701de"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.7"

[[deps.Isoband]]
deps = ["isoband_jll"]
git-tree-sha1 = "f9b6d97355599074dc867318950adaa6f9946137"
uuid = "f1662d9f-8043-43de-a69a-05efc1cc6ff4"
version = "0.1.1"

[[deps.IterTools]]
git-tree-sha1 = "123311cf9834c6ee6a8347bba9af68f255615391"
uuid = "c8e1da08-722c-5040-9ed9-7db0dc04731e"
version = "1.11.0"

[[deps.IterativeSolvers]]
deps = ["LinearAlgebra", "Printf", "Random", "RecipesBase", "SparseArrays"]
git-tree-sha1 = "59545b0a2b27208b0650df0a46b8e3019f85055b"
uuid = "42fd0dbc-a981-5370-80f2-aaf504508153"
version = "0.9.4"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "7204148362dafe5fe6a273f855b8ccbe4df8173e"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.8.0"

[[deps.JSON]]
deps = ["Dates", "Logging", "Parsers", "PrecompileTools", "StructUtils", "UUIDs", "Unicode"]
git-tree-sha1 = "06d90f699285d055e34f0b014636a75a17ff2252"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "1.13.4"

    [deps.JSON.extensions]
    JSONArrowExt = ["ArrowTypes"]
    JSONSerializationExt = ["Serialization"]

    [deps.JSON.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"
    Serialization = "9e88b42a-f829-5b0c-bbe9-9e923198166b"

[[deps.JpegTurbo]]
deps = ["CEnum", "FileIO", "ImageCore", "JpegTurbo_jll", "TOML"]
git-tree-sha1 = "9496de8fb52c224a2e3f9ff403947674517317d9"
uuid = "b835a17e-a41a-41e7-81f0-2f016b05efe0"
version = "0.1.6"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e06b451acfb1c6fa5ea753b5042207226271f455"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.2.1+0"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.KernelDensity]]
deps = ["Distributions", "DocStringExtensions", "FFTA", "Interpolations", "StatsBase"]
git-tree-sha1 = "19fa81989298fc2fb103fee29b03c5284f17e8a5"
uuid = "5ab0869b-81aa-558d-bb23-cbf5423bbe9b"
version = "0.6.13"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6d7c65411dda4bfa0beb7490476122b4f805cf31"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.3.0+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e5b100780d4d30d63b4618d7930d48af409c1772"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "23.1.1+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "f88f3ccef05a6a72a0cf0ed417c8fd68530f4ab2"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.1"

[[deps.Latexify]]
deps = ["Format", "Ghostscript_jll", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "OrderedCollections", "Requires"]
git-tree-sha1 = "c4a2d15187970812e9fa58e7128a6a1f2d86b26c"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.16.18"

    [deps.Latexify.extensions]
    DataFramesExt = "DataFrames"
    SparseArraysExt = "SparseArrays"
    SymEngineExt = "SymEngine"
    TectonicExt = "tectonic_jll"

    [deps.Latexify.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SymEngine = "123dc426-2d89-5057-bbad-38513e3affd8"
    tectonic_jll = "d7dd28d6-a5e6-559c-9131-7eb760cdacc5"

[[deps.LayoutPointers]]
deps = ["ArrayInterface", "LinearAlgebra", "ManualMemory", "SIMDTypes", "Static", "StaticArrayInterface"]
git-tree-sha1 = "a9eaadb366f5493a5654e843864c13d8b107548c"
uuid = "10f19ff3-798f-405d-979b-55457f8fc047"
version = "0.1.17"

[[deps.LazyArtifacts]]
deps = ["Artifacts", "Pkg"]
uuid = "4af54fe1-eca0-43a8-85a7-787d91b784e3"
version = "1.11.0"

[[deps.LazyJLLWrappers]]
deps = ["Artifacts", "Libdl", "Pkg", "Preferences", "TOML"]
git-tree-sha1 = "4753919f2a12d14862eab9e4e4cfa2ed08af48d3"
uuid = "21706172-204c-4d4f-5420-656854206f44"
version = "1.2.7"

[[deps.LazyModules]]
git-tree-sha1 = "a560dd966b386ac9ae60bdd3a3d3a326062d3c3e"
uuid = "8cdb02fc-e678-4876-92c5-9defec4f444e"
version = "0.3.1"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.15.0+0"

[[deps.LibGit2]]
deps = ["LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.9.0+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "OpenSSL_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.3+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c8da7e6a91781c41a863611c7e966098d783c57a"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.4.7+0"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "LazyJLLWrappers", "Libdl"]
git-tree-sha1 = "7b395350a0ba7cf31fd533af9f59ebc8eb144e08"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.1"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b8a91037379e1fd661e9b5ff3d7a770424b1f9f2"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.42.4+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "aebd334d06cee9f24cea70bd19a39749daf73881"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.3+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "9e887184f306b28dbfcff88cefbb0ec80f1aa9e0"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.42.4+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.12.0"

[[deps.LinearOperatorCollection]]
deps = ["Adapt", "InteractiveUtils", "LinearAlgebra", "LinearOperators", "OhMyThreads", "Random", "Reexport", "SparseArrays"]
git-tree-sha1 = "280cae8a51e4c45a8364d7bf36a4892b353101d8"
uuid = "a4a2c56f-fead-462a-a3ab-85921a5f2575"
version = "2.5.1"

    [deps.LinearOperatorCollection.extensions]
    LinearOperatorFFTWExt = "FFTW"
    LinearOperatorGPUArraysExt = "GPUArrays"
    LinearOperatorNFFTExt = ["AbstractNFFTs", "FFTW"]
    LinearOperatorNonuniformFFTsExt = ["AbstractNFFTs", "NonuniformFFTs", "FFTW"]
    LinearOperatorRadonKAExt = "RadonKA"
    LinearOperatorWaveletExt = "Wavelets"

    [deps.LinearOperatorCollection.weakdeps]
    AbstractNFFTs = "7f219486-4aa7-41d6-80a7-e08ef20ceed7"
    FFTW = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
    NFFT = "efe261a4-0d2b-5849-be55-fc731d526b0d"
    NonuniformFFTs = "cd96f58b-6017-4a02-bb9e-f4d81626177f"
    RadonKA = "86de8297-835b-47df-b249-c04e8db91db5"
    Wavelets = "29a6e085-ba6d-5f35-a997-948ac2efa89a"

[[deps.LinearOperators]]
deps = ["FastClosures", "LinearAlgebra", "Printf", "SparseArrays", "TimerOutputs"]
git-tree-sha1 = "acc30fe686210acd36b0726c3f7b3fffc82ecb03"
uuid = "5c8ed15e-5a4c-59e4-a42b-c7e8811fb125"
version = "2.14.4"

    [deps.LinearOperators.extensions]
    LinearOperatorsAMDGPUExt = "AMDGPU"
    LinearOperatorsCUDAExt = "CUDA"
    LinearOperatorsChainRulesCoreExt = "ChainRulesCore"
    LinearOperatorsJLArraysExt = "JLArrays"
    LinearOperatorsLDLFactorizationsExt = "LDLFactorizations"
    LinearOperatorsMetalExt = "Metal"
    LinearOperatorsOpNormExt = ["Arpack", "TSVD", "GenericLinearAlgebra"]

    [deps.LinearOperators.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    Arpack = "7d9fca2a-8960-54d3-9f78-7d1dccf2cb97"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    GenericLinearAlgebra = "14197337-ba66-59df-a3e3-ca00e7dcff7a"
    JLArrays = "27aeb0d3-9eb9-45fb-866b-73c2ecf80fcb"
    LDLFactorizations = "40e66cde-538c-5869-a4ad-c39174c6795b"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    TSVD = "9449cd9e-2762-5aa3-a617-5413e99d722e"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "52847246e86dd3dd88c39716748c57fd2bc43dce"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "1.0.6"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MAT]]
deps = ["CodecZlib", "Dates", "HDF5", "OrderedCollections", "PooledArrays", "SparseArrays", "StringEncodings", "StructUtils", "Tables"]
git-tree-sha1 = "4ca9560153a5cb28a567c029bbe27290d2f325d6"
uuid = "23992714-dd62-5051-b70f-ba57cb901cac"
version = "0.13.0"

    [deps.MAT.extensions]
    MATTimeZonesExt = "TimeZones"

    [deps.MAT.weakdeps]
    TimeZones = "f269a46b-ccf7-5d73-abea-4c690281aa53"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MKL_jll]]
deps = ["Artifacts", "IntelOpenMP_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "oneTBB_jll"]
git-tree-sha1 = "282cadc186e7b2ae0eeadbd7a4dffed4196ae2aa"
uuid = "856f044c-d86e-5d09-b602-aeab76dc8ba7"
version = "2025.2.0+0"

[[deps.MPIABI_jll]]
deps = ["Artifacts", "Hwloc_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "MPIPreferences", "TOML"]
git-tree-sha1 = "42e2cada9f35500b4d227106ce2b60e85d9f15bc"
uuid = "b5ada748-db0f-5fc0-8972-9331c762740c"
version = "1.0.1+0"

[[deps.MPICH_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Hwloc_jll", "JLLWrappers", "Libdl", "MPIPreferences", "TOML"]
git-tree-sha1 = "08cb47f95a2f1b795e43a9e4f9783e68ecdc1ca6"
uuid = "7cb0a576-ebde-5e09-9194-50597f1243b4"
version = "5.0.3+0"

[[deps.MPIPreferences]]
deps = ["Libdl", "Preferences"]
git-tree-sha1 = "8e98d5d80b87403c311fd51e8455d4546ba7a5f8"
uuid = "3da0fdf6-3ccc-4f1b-acd9-58baa6c99267"
version = "0.1.12"

[[deps.MPItrampoline_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "MPIPreferences", "TOML"]
git-tree-sha1 = "09a99227205419c00e734f413ee98c18bc1b02e4"
uuid = "f1f71cc9-e9ae-5b93-9b94-4fe0e1ad3748"
version = "5.5.7+0"

[[deps.MRIBase]]
deps = ["AbstractNFFTs", "LinearAlgebra", "NFFTTools"]
git-tree-sha1 = "085cc7b8873c752001e178b693e0aa25f8c0246a"
uuid = "f7771a9a-6e57-4e71-863b-6e4b6a2f17df"
version = "0.4.6"

[[deps.MRIOperators]]
deps = ["Adapt", "LinearAlgebra", "LinearOperatorCollection", "LinearOperators", "MRIBase", "NFFT", "OhMyThreads", "Printf", "Reexport", "StatsBase", "TSVD", "Wavelets"]
git-tree-sha1 = "0abba0db38406c7a1e8b444b163ff50b90b696fb"
uuid = "fb1137e3-90a6-46ce-a672-6e1e53d120f2"
version = "0.4.3"

    [deps.MRIOperators.extensions]
    MRIOperatorsGPUArraysExt = ["GPUArrays", "KernelAbstractions"]

    [deps.MRIOperators.weakdeps]
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"

[[deps.MRIReco]]
deps = ["AxisArrays", "LinearAlgebra", "MRIBase", "MRIOperators", "OhMyThreads", "PrecompileTools", "ProgressMeter", "Random", "Reexport", "RegularizedLeastSquares", "Unitful"]
git-tree-sha1 = "a2a2c5e9648c53579e1e0dde222d49ea4b488057"
uuid = "bdf86e05-2d2b-5731-a332-f3fe1f9e047f"
version = "0.9.2"

    [deps.MRIReco.extensions]
    MRIRecoGPUArraysExt = "GPUArrays"

    [deps.MRIReco.weakdeps]
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"

[[deps.MacroTools]]
git-tree-sha1 = "8411b920f59d8c0e5bab56748e0619275dc13bbb"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.17"

[[deps.Makie]]
deps = ["Animations", "Base64", "CRC32c", "ColorBrewer", "ColorSchemes", "ColorTypes", "Colors", "ComputePipeline", "Contour", "Dates", "DelaunayTriangulation", "Distributions", "DocStringExtensions", "Downloads", "FFMPEG_jll", "FastInterpolations", "FileIO", "FilePaths", "FixedPointNumbers", "Format", "FreeType", "FreeTypeAbstraction", "GeometryBasics", "GridLayoutBase", "ImageBase", "ImageIO", "InteractiveUtils", "Interpolations", "IntervalSets", "InverseFunctions", "Isoband", "KernelDensity", "LaTeXStrings", "LinearAlgebra", "MacroTools", "Markdown", "MathTeXEngine", "Observables", "OffsetArrays", "PNGFiles", "Packing", "Pkg", "PlotUtils", "PolygonOps", "PrecompileTools", "Printf", "REPL", "Random", "RelocatableFolders", "Scratch", "ShaderAbstractions", "SignedDistanceFields", "SparseArrays", "Statistics", "StatsBase", "StatsFuns", "StructArrays", "TriplotBase", "UnicodeFun", "Unitful"]
git-tree-sha1 = "8ff1cd11162828e9f517e32d83b49d2af63391c6"
uuid = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
version = "0.24.17"

    [deps.Makie.extensions]
    MakieDynamicQuantitiesExt = "DynamicQuantities"

    [deps.Makie.weakdeps]
    DynamicQuantities = "06fc5a27-2a28-4c7c-a15d-362465fb6821"

[[deps.ManualMemory]]
git-tree-sha1 = "bcaef4fc7a0cfe2cba636d84cda54b5e4e4ca3cd"
uuid = "d125e4d3-2237-4719-b19c-fa641b8a4667"
version = "0.1.8"

[[deps.MappedArrays]]
git-tree-sha1 = "0ee4497a4e80dbd29c058fcee6493f5219556f40"
uuid = "dbb5928d-eab1-5f90-85c2-b9b0edb7c900"
version = "0.4.3"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MathTeXEngine]]
deps = ["AbstractTrees", "Automa", "DataStructures", "FreeTypeAbstraction", "GeometryBasics", "LaTeXStrings", "REPL", "RelocatableFolders", "UnicodeFun"]
git-tree-sha1 = "aa1078778be5a8e5259ff04fbc3d258b3e78d464"
uuid = "0a4f8689-d25c-4efe-a92b-7142dfc1aa53"
version = "0.6.9"

[[deps.Memoize]]
deps = ["MacroTools"]
git-tree-sha1 = "2b1dfcba103de714d31c033b5dacc2e4a12c7caa"
uuid = "c03570c3-d221-55d1-a50c-7939bbd78826"
version = "0.4.4"

[[deps.MicrosoftMPI_jll]]
deps = ["Artifacts", "JLLWrappers", "LazyArtifacts", "Libdl", "MPIPreferences", "TOML"]
git-tree-sha1 = "3350d35d0ebcf7ccee0c66290b8e95d82419ef6f"
uuid = "9237b28f-5490-5468-be7b-bb81f5f5e6cf"
version = "10.1.5+0"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "d9d20d6eb2a3290ba5c70a1c013b45305cc39c9e"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.1"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MosaicViews]]
deps = ["MappedArrays", "OffsetArrays", "PaddedViews", "StackViews"]
git-tree-sha1 = "7b86a5d4d70a9f5cdf2dacb3cbe6d251d1a61dbe"
uuid = "e94cdb99-869f-56ef-bcf0-1ae2bcbe0389"
version = "0.3.4"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2025.11.4"

[[deps.MuladdMacro]]
deps = ["PrecompileTools"]
git-tree-sha1 = "283bf85d4a767481dd924dff0eee1735e95f449e"
uuid = "46d2c3a1-f734-5fdb-9937-b9b9aeba4221"
version = "0.2.7"

[[deps.NFFT]]
deps = ["AbstractNFFTs", "BasicInterpolators", "Distributed", "FFTW", "LinearAlgebra", "OhMyThreads", "PrecompileTools", "Printf", "Random", "Reexport", "SparseArrays", "SpecialFunctions"]
git-tree-sha1 = "9a1ecb7604507a6c0c77723b93dba335b5029cb1"
uuid = "efe261a4-0d2b-5849-be55-fc731d526b0d"
version = "0.14.3"

    [deps.NFFT.extensions]
    NFFTGPUArraysExt = ["Adapt", "GPUArrays"]

    [deps.NFFT.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"

[[deps.NFFTTools]]
deps = ["AbstractFFTs", "AbstractNFFTs", "FFTW", "LinearAlgebra"]
git-tree-sha1 = "e20ac21560b314a7c38c4cd2fdcece34c66f36b6"
uuid = "7424e34d-94f7-41d6-98a0-85abaf1b6c91"
version = "0.2.7"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "676c0f1c1c34224d6869675047a54b42fdc7b8c5"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.5"

[[deps.Netpbm]]
deps = ["FileIO", "ImageCore", "ImageMetadata"]
git-tree-sha1 = "d92b107dbb887293622df7697a2223f9f8176fcd"
uuid = "f09324ee-3d7c-5217-9330-fc30815ba969"
version = "1.1.1"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.Observables]]
git-tree-sha1 = "7438a59546cf62428fc9d1bc94729146d37a7225"
uuid = "510215fc-4207-5dde-b226-833fc4488ee2"
version = "0.5.5"

[[deps.OffsetArrays]]
git-tree-sha1 = "750d0f2b5aac238d50dfee5f7a44fae3175a3305"
uuid = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"
version = "1.18.0"
weakdeps = ["Adapt"]

    [deps.OffsetArrays.extensions]
    OffsetArraysAdaptExt = "Adapt"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OhMyThreads]]
deps = ["BangBang", "ChunkSplitters", "ScopedValues", "StableTasks", "TaskLocalValues"]
git-tree-sha1 = "a73a90d87e3f941f5084d34d56934c2fb59dd9b1"
uuid = "67456a42-1dca-4109-a031-0a68de7e3ad5"
version = "0.8.9"
weakdeps = ["Markdown", "ProgressMeter"]

    [deps.OhMyThreads.extensions]
    MarkdownExt = "Markdown"
    ProgressMeterExt = "ProgressMeter"

[[deps.OpenBLASConsistentFPCSR_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "38a93f17e431141c6470bb67a88952a7c4f0e928"
uuid = "6cdc7f73-28fd-5e50-80fb-958a8875b1af"
version = "0.3.34+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.29+0"

[[deps.OpenEXR]]
deps = ["Colors", "FileIO", "OpenEXR_jll"]
git-tree-sha1 = "97db9e07fe2091882c765380ef58ec553074e9c7"
uuid = "52e1d378-f018-4a11-a4be-720524705ac7"
version = "0.3.3"

[[deps.OpenEXR_jll]]
deps = ["Artifacts", "Imath_jll", "JLLWrappers", "Libdl", "OpenJPH_jll", "Zlib_jll", "Zstd_jll", "libdeflate_jll"]
git-tree-sha1 = "f830016dd5ff36dd0b70e57c5b1563cc8559b4db"
uuid = "18a262bb-aa17-5467-a713-aee519bc75cb"
version = "3.5.5+0"

[[deps.OpenJPH_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libtiff_jll"]
git-tree-sha1 = "1b1f3cabb1130670812b848f4623d69d578ea805"
uuid = "95196869-6d61-5868-8eee-c38c33804e0c"
version = "0.32.0+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenMPI_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Hwloc_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "MPIPreferences", "TOML", "Zlib_jll"]
git-tree-sha1 = "0dba69ef957d790d41484ca7c20212c5ac806738"
uuid = "fe0851c0-eecd-5654-98d4-656369965a5c"
version = "5.0.14+0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.4+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e2bb57a313a74b8104064b7efd01406c0a50d2ff"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.6.1+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "b079a6affebde167dad8ffe0d670b53917fbcb68"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "2.0.3"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.44.0+1"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "123266c25174ef6c8d4718920abc206452cf8de6"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.41"
weakdeps = ["StatsBase"]

    [deps.PDMats.extensions]
    StatsBaseExt = "StatsBase"

[[deps.PNGFiles]]
deps = ["Base64", "CEnum", "ImageCore", "IndirectArrays", "OffsetArrays", "libpng_jll"]
git-tree-sha1 = "32b657a0d57c310a1a172bfc8c8cf68c5e674323"
uuid = "f57f5aa1-a3ce-4bc8-8ab9-96f992907883"
version = "0.4.5"

[[deps.Packing]]
deps = ["GeometryBasics"]
git-tree-sha1 = "bc5bf2ea3d5351edf285a06b0016788a121ce92c"
uuid = "19eb6ba3-879d-56ad-ad62-d5c202156566"
version = "0.5.1"

[[deps.PaddedViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "0fac6313486baae819364c52b4f483450a9d793f"
uuid = "5432bcbf-9aad-5242-b902-cca2824c8663"
version = "0.5.12"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1912a9f1b9ca55005b03ba075f8e19993583e237"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.58.2+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools"]
git-tree-sha1 = "e5ae52d1f4f19a9591d615cb0f1ef8d415b40933"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "3.0.6"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "e4a6721aa89e62e5d4217c0b21bd714263779dda"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.46.4+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.12.1"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PkgVersion]]
deps = ["Pkg"]
git-tree-sha1 = "f9501cc0430a26bc3d156ae1b5b0c1b47af4d6da"
uuid = "eebad327-c553-4316-9ea0-9fa01ccd7688"
version = "0.3.3"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Reexport", "Statistics"]
git-tree-sha1 = "ddcc36fd83fb4cd459a53c891981697bde0d3de6"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.5.1"

[[deps.PlutoTeachingTools]]
deps = ["Downloads", "HypertextLiteral", "Latexify", "Markdown", "PlutoUI"]
git-tree-sha1 = "5d103af2482cccf2d9737c365a2d53af0597df95"
uuid = "661c6b06-c737-4d37-b85c-46df65de6f69"
version = "0.5.0"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "9869376035f47756b8b8e711fd0d06a06d51da6f"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.84"

[[deps.PolygonOps]]
git-tree-sha1 = "77b3d3605fc1cd0b42d95eba87dfcd2bf67d5ff6"
uuid = "647866c9-e3ac-4575-94e7-e3d426903924"
version = "0.1.2"

[[deps.Polynomials]]
deps = ["LinearAlgebra", "OrderedCollections", "Setfield", "SparseArrays"]
git-tree-sha1 = "d86ea3a5364b306b8547e02741830e69c2d04448"
uuid = "f27b6e38-b328-58d1-80ce-0feddd5e7a45"
version = "4.1.6"

    [deps.Polynomials.extensions]
    PolynomialsChainRulesCoreExt = "ChainRulesCore"
    PolynomialsFFTWExt = "FFTW"
    PolynomialsMakieExt = "Makie"
    PolynomialsMutableArithmeticsExt = "MutableArithmetics"
    PolynomialsRecipesBaseExt = "RecipesBase"

    [deps.Polynomials.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    FFTW = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
    Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
    MutableArithmetics = "d8a4904e-b15c-11e9-3269-09a3773c0cb0"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"

[[deps.PooledArrays]]
deps = ["DataAPI", "Future"]
git-tree-sha1 = "36d8b4b899628fb92c2749eb488d884a926614d3"
uuid = "2dfb63ee-cc39-5dd5-95bd-886bf059d720"
version = "1.4.3"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "1e697ad6f68af89cd3651bbe9b4a7b5d800adf5a"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.4.0"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "aef1987d90dcc2e2cbd919ad10b2d25bcce4f418"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.6.1"

[[deps.PrettyTables]]
deps = ["Crayons", "LaTeXStrings", "Markdown", "PrecompileTools", "Printf", "REPL", "Reexport", "StringManipulation", "StyledStrings", "Tables"]
git-tree-sha1 = "eeac4c9337f876c3c32b8da732141953567f57c9"
uuid = "08abe8d2-0d0c-5749-adfa-8a2ac140af0d"
version = "3.5.1"

    [deps.PrettyTables.extensions]
    PrettyTablesExcelExt = "XLSX"
    PrettyTablesTypstryExt = "Typstry"
    PrettyTablesWriteDocxExt = "WriteDocx"

    [deps.PrettyTables.weakdeps]
    Typstry = "f0ed7684-a786-439e-b1e3-3b82803b501e"
    WriteDocx = "d049ceea-54ee-41d7-a26f-ba29db3b6599"
    XLSX = "fdbf4ff8-1666-58a4-91e7-1b58723a45e0"

[[deps.Primes]]
deps = ["IntegerMathUtils"]
git-tree-sha1 = "25cdd1d20cd005b52fc12cb6be3f75faaf59bb9b"
uuid = "27ebfcd6-29c5-5fa9-bf4b-fb8fc14df3ae"
version = "0.5.7"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.ProgressMeter]]
deps = ["Printf"]
git-tree-sha1 = "ce5ba3edfdeba107a721748d53b5f5887f415853"
uuid = "92933f4c-e287-5a05-a399-4b506db050ca"
version = "1.13.0"

    [deps.ProgressMeter.extensions]
    ProgressMeterDistributedExt = "Distributed"
    ProgressMeterIJuliaExt = "IJulia"

    [deps.ProgressMeter.weakdeps]
    Distributed = "8ba89e20-285c-5b6f-9357-94700520ee1b"
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"

[[deps.PtrArrays]]
git-tree-sha1 = "4fbbafbc6251b883f4d2705356f3641f3652a7fe"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.4.0"

[[deps.QOI]]
deps = ["ColorTypes", "FileIO", "FixedPointNumbers"]
git-tree-sha1 = "dd58036d3b9b072a1ad7c911b5da397862f8aa63"
uuid = "4b34888f-f399-49d4-9bb3-47ed5cae4e65"
version = "1.0.3"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "5e8e8b0ab68215d7a2b14b9921a946fee794749e"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.11.3"

    [deps.QuadGK.extensions]
    QuadGKEnzymeExt = "Enzyme"

    [deps.QuadGK.weakdeps]
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"

[[deps.REPL]]
deps = ["InteractiveUtils", "JuliaSyntaxHighlighting", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RangeArrays]]
git-tree-sha1 = "b9039e93773ddcfc828f12aadf7115b4b4d225f5"
uuid = "b3c3ace0-ae52-54e7-9d0b-2c1406fd6b9d"
version = "0.3.2"

[[deps.Ratios]]
deps = ["Requires"]
git-tree-sha1 = "1342a47bf3260ee108163042310d26f2be5ec90b"
uuid = "c84ed2f1-dad5-54f0-aa8e-dbefe2724439"
version = "0.4.5"
weakdeps = ["FixedPointNumbers"]

    [deps.Ratios.extensions]
    RatiosFixedPointNumbersExt = "FixedPointNumbers"

[[deps.RecipesBase]]
deps = ["PrecompileTools"]
git-tree-sha1 = "0c0dcffc464cda2ff33fc8ffc1dd1bdd53cd98be"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.4.0"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RegularizedLeastSquares]]
deps = ["InteractiveUtils", "IterativeSolvers", "LinearAlgebra", "LinearOperatorCollection", "LinearOperators", "OhMyThreads", "Random", "ShiftedArrays", "SparseArrays", "Statistics", "StatsBase", "VectorizationBase"]
git-tree-sha1 = "b70c3c3e9ad3b13fec0cc40310ec152cd3fea4d8"
uuid = "1e9c538a-f78c-5de5-8ffb-0b6dbe892d23"
version = "0.16.13"

    [deps.RegularizedLeastSquares.extensions]
    RegularizedLeastSquaresCUDAExt = "CUDA"
    RegularizedLeastSquaresGPUArraysExt = ["GPUArrays", "KernelAbstractions"]

    [deps.RegularizedLeastSquares.weakdeps]
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "5b3d50eb374cea306873b371d3f8d3915a018f0b"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.9.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6d40b2fe70437b01397d2a4d5b020008da4e7019"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.5.2+0"

[[deps.Roots]]
deps = ["Accessors", "CommonSolve", "Printf"]
git-tree-sha1 = "527efb2e4173311676bf3b2d603ba88d9f0f19c0"
uuid = "f2b01f46-fcfa-551c-844a-d8ac1e96c665"
version = "3.0.16"

    [deps.Roots.extensions]
    RootsChainRulesCoreExt = "ChainRulesCore"
    RootsForwardDiffExt = "ForwardDiff"
    RootsIntervalRootFindingExt = "IntervalRootFinding"
    RootsSymPyExt = "SymPy"
    RootsSymPyPythonCallExt = "SymPyPythonCall"
    RootsUnitfulExt = "Unitful"

    [deps.Roots.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    IntervalRootFinding = "d2bf35a9-74e0-55ec-b149-d360ff49b807"
    SymPy = "24249f21-da20-56a4-8eb1-6a02cf4ae2e6"
    SymPyPythonCall = "bc8888f7-b21e-4b7c-a06a-5d9c9496438c"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.RoundingEmulator]]
git-tree-sha1 = "40b9edad2e5287e05bd413a38f61a8ff55b9557b"
uuid = "5eaf0fd0-dfba-4ccb-bf02-d820a40db705"
version = "0.2.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.SIMD]]
deps = ["PrecompileTools"]
git-tree-sha1 = "0651e0ac84b2027c5f227c058d37f81b5be373bd"
uuid = "fdea26ae-647d-5447-a871-4b548cad5224"
version = "3.8.2"

[[deps.SIMDTypes]]
git-tree-sha1 = "330289636fb8107c5f32088d2741e9fd7a061a5c"
uuid = "94e857df-77ce-4151-89e5-788b33177be4"
version = "0.1.0"

[[deps.SciMLPublic]]
deps = ["PrecompileTools"]
git-tree-sha1 = "74685afb51732a464fbce79a72708f7c4203ceb7"
uuid = "431bcebd-1456-4ced-9d72-93c2757fff0b"
version = "1.3.0"

[[deps.ScopedValues]]
deps = ["HashArrayMappedTries", "Logging"]
git-tree-sha1 = "67a144433c4ce877ee6d1ada69a124d6b1ecf7be"
uuid = "7e506255-f358-4e82-b7e4-beb19740aa63"
version = "1.6.2"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.Setfield]]
deps = ["ConstructionBase", "Future", "MacroTools", "StaticArraysCore"]
git-tree-sha1 = "89880a2cca5cabc68c9023f58e544beda1d2fc1f"
uuid = "efcf1570-3423-57d1-acb7-fd33fddbac46"
version = "1.2.0"

[[deps.ShaderAbstractions]]
deps = ["ColorTypes", "FixedPointNumbers", "GeometryBasics", "LinearAlgebra", "Observables", "StaticArrays"]
git-tree-sha1 = "57aa595158717ef165e6f5ab639fe2e3178c0a2b"
uuid = "65257c39-d410-5151-9873-9b3e5be5013e"
version = "0.5.1"

[[deps.SharedArrays]]
deps = ["Distributed", "Mmap", "Random", "Serialization"]
uuid = "1a1011a3-84de-559e-8e89-a11a2f7dc383"
version = "1.11.0"

[[deps.ShiftedArrays]]
git-tree-sha1 = "503688b59397b3307443af35cd953a13e8005c16"
uuid = "1277b4bf-5013-50f5-be3d-901d8477a67a"
version = "2.0.0"

[[deps.SignedDistanceFields]]
deps = ["Statistics"]
git-tree-sha1 = "3949ad92e1c9d2ff0cd4a1317d5ecbba682f4b92"
uuid = "73760f76-fbc4-59ce-8f25-708e95d2df96"
version = "0.4.1"

[[deps.SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "7ddb0b49c109481b046972c0e4ab02b2127d6a75"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.6"

[[deps.Sixel]]
deps = ["Dates", "FileIO", "ImageCore", "IndirectArrays", "OffsetArrays", "REPL", "libsixel_jll"]
git-tree-sha1 = "2c79185e5261b159474903598c571ddd9f12ff7b"
uuid = "45858cf5-a6b0-47a3-bbea-62219f50df47"
version = "0.1.6"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "13cd91cc9be159e3f4d95b857fa2aa383b53772a"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.3"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.12.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "d1a08b3cb5d1470a2b6dc98ba644f1436d5a740f"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.9.2"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.StableTasks]]
git-tree-sha1 = "c4f6610f85cb965bee5bfafa64cbeeda55a4e0b2"
uuid = "91464d47-22a1-43fe-8b7f-2d57ee82463f"
version = "0.1.7"

[[deps.StackViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "be1cf4eb0ac528d96f5115b4ed80c26a8d8ae621"
uuid = "cae243ae-269e-4f55-b966-ac2d0dc13c15"
version = "0.1.2"

[[deps.Static]]
deps = ["CommonWorldInvalidations", "IfElse", "PrecompileTools", "SciMLPublic"]
git-tree-sha1 = "474a5283ad435618090122872eea6a8165ea6bcf"
uuid = "aedffcd0-7271-4cad-89d0-dc628f76c6d3"
version = "1.4.6"

[[deps.StaticArrayInterface]]
deps = ["ArrayInterface", "Compat", "IfElse", "LinearAlgebra", "PrecompileTools", "SciMLPublic", "Static"]
git-tree-sha1 = "2a635e15d5035c53b345077c947f31ff91744078"
uuid = "0d7ed370-da01-4f52-bd93-41d350b8b718"
version = "1.10.0"
weakdeps = ["OffsetArrays", "StaticArrays"]

    [deps.StaticArrayInterface.extensions]
    StaticArrayInterfaceOffsetArraysExt = "OffsetArrays"
    StaticArrayInterfaceStaticArraysExt = "StaticArrays"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "e2d2ac3446375f17ddd340b197c2ea9fffbb6daa"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.26"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "bf7e2d0d9ed9ac2a652fd598c0f784910cc759f2"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.5"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "e2b53ce13a53367e96601081e33d34746b571bad"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.5"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "IrrationalConstants", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "85faad09701372d7cbd37f3d1acdc06986d495dc"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.14"

[[deps.StatsFuns]]
deps = ["HypergeometricFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "8e2409a154c54afbd3d1a0c1da97d5e7e4397f26"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "2.3.1"
weakdeps = ["ChainRulesCore", "InverseFunctions"]

    [deps.StatsFuns.extensions]
    ChainRulesCoreExt = "ChainRulesCore"
    InverseFunctionsExt = "InverseFunctions"

[[deps.StringEncodings]]
deps = ["Libiconv_jll"]
git-tree-sha1 = "b765e46ba27ecf6b44faf70df40c57aa3a547dcb"
uuid = "69024149-9ee7-55f6-a4c4-859efe599b68"
version = "0.3.7"

[[deps.StringManipulation]]
deps = ["PrecompileTools", "StyledStrings"]
git-tree-sha1 = "9e3a02d73a8f0a9be04e677dbef758aab40f8bea"
uuid = "892a3eda-7b42-436c-8928-eab12a02cf0e"
version = "0.6.1"

[[deps.StructArrays]]
deps = ["ConstructionBase", "DataAPI", "Tables"]
git-tree-sha1 = "4daaddbe37aa80b4551bf7c56adf53e7cfcdf35a"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.7.4"

    [deps.StructArrays.extensions]
    AdaptExt = "Adapt"
    GPUArraysCoreExt = "GPUArraysCore"
    KernelAbstractionsExt = "KernelAbstractions"
    LinearAlgebraExt = "LinearAlgebra"
    SparseArraysExt = "SparseArrays"
    StaticArraysExt = "StaticArrays"

    [deps.StructArrays.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.StructUtils]]
deps = ["Dates", "UUIDs"]
git-tree-sha1 = "d9cfc07e1d1a8985aa9d03870d642b5d7ab2cf33"
uuid = "ec057cc2-7a8d-4b58-b3b3-92acb9f63b42"
version = "2.12.1"

    [deps.StructUtils.extensions]
    StructUtilsDBInterfaceExt = ["DBInterface", "Tables"]
    StructUtilsDataFramesExt = ["DataFrames"]
    StructUtilsLazilyInitializedFieldsExt = ["LazilyInitializedFields"]
    StructUtilsMeasurementsExt = ["Measurements"]
    StructUtilsStaticArraysCoreExt = ["StaticArraysCore"]
    StructUtilsTablesExt = ["Tables"]

    [deps.StructUtils.weakdeps]
    DBInterface = "a10d1c49-ce27-4219-8d33-6db1a4562965"
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    LazilyInitializedFields = "0e77f7df-68c5-4e49-93ce-4cd80f5598bf"
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    StaticArraysCore = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.8.3+2"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TSVD]]
deps = ["Adapt", "LinearAlgebra"]
git-tree-sha1 = "c39caef6bae501e5607a6caf68dd9ac6e8addbcb"
uuid = "9449cd9e-2762-5aa3-a617-5413e99d722e"
version = "0.4.4"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "a94d9bdda1b7bed0046cea645639ab3f62196fac"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.14.0"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TaskLocalValues]]
git-tree-sha1 = "67e469338d9ce74fc578f7db1736a74d93a49eb8"
uuid = "ed4db957-447d-4319-bfb6-7fa9ae7ecf34"
version = "0.1.3"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TiffImages]]
deps = ["CodecZstd", "ColorTypes", "DataStructures", "DocStringExtensions", "FileIO", "FixedPointNumbers", "IndirectArrays", "Inflate", "Mmap", "OffsetArrays", "PkgVersion", "PrecompileTools", "ProgressMeter", "SIMD", "UUIDs"]
git-tree-sha1 = "caba7c595e8a8c4e9fb72c9b08c14f7a131b7a58"
uuid = "731e570b-9d59-4bfa-96dc-6df516fadf69"
version = "0.11.10"

[[deps.TimerOutputs]]
deps = ["ExprTools", "PrettyTables", "Printf", "Tables"]
git-tree-sha1 = "30350f9ca2e26d58ed7abab3461494d42e0c223e"
uuid = "a759f4b9-e2f1-59dc-863e-4aeb61b1ea8f"
version = "1.2.3"

    [deps.TimerOutputs.extensions]
    FlameGraphsExt = "FlameGraphs"

    [deps.TimerOutputs.weakdeps]
    FlameGraphs = "08572546-2f56-4bcf-ba4e-bab62c3a3f89"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.TriplotBase]]
git-tree-sha1 = "4d4ed7f294cda19382ff7de4c137d24d16adc89b"
uuid = "981d1d27-644d-49a2-9326-4793e63143c3"
version = "0.1.0"

[[deps.URIs]]
deps = ["Serialization"]
git-tree-sha1 = "eb3b85ca904a1d1647b15acc091b113b8874b648"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.7.3"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "1f0f9f401753701a7e4113b5056ca38d33875b55"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.29.0"

    [deps.Unitful.extensions]
    ConstructionBaseUnitfulExt = "ConstructionBase"
    ForwardDiffExt = "ForwardDiff"
    InverseFunctionsUnitfulExt = "InverseFunctions"
    LatexifyExt = ["Latexify", "LaTeXStrings"]
    NaNMathExt = "NaNMath"
    PrintfExt = "Printf"

    [deps.Unitful.weakdeps]
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"
    LaTeXStrings = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
    Latexify = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
    NaNMath = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
    Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.VectorizationBase]]
deps = ["ArrayInterface", "CPUSummary", "HostCPUFeatures", "IfElse", "LayoutPointers", "Libdl", "LinearAlgebra", "SIMDTypes", "Static", "StaticArrayInterface"]
git-tree-sha1 = "807a234dc5e6132dd6cf4c9317ca0917c4001ab3"
uuid = "3d5dd08c-fd9d-11e8-17fa-ed2836048c2f"
version = "0.21.74"

[[deps.Wavelets]]
deps = ["DSP", "LinearAlgebra", "Reexport", "SpecialFunctions", "Statistics"]
git-tree-sha1 = "e50c5e157177002ebe6bd921596db92ae9e0c73b"
uuid = "29a6e085-ba6d-5f35-a997-948ac2efa89a"
version = "0.10.2"

    [deps.Wavelets.extensions]
    WaveletsGPUExt = ["GPUArrays", "KernelAbstractions"]

    [deps.Wavelets.weakdeps]
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"

[[deps.WebP]]
deps = ["CEnum", "ColorTypes", "FileIO", "FixedPointNumbers", "ImageCore", "libwebp_jll"]
git-tree-sha1 = "aa1ca3c47f119fbdae8770c29820e5e6119b83f2"
uuid = "e3aaa7dc-3e4b-44e0-be63-ffb868ccd7c1"
version = "0.1.3"

[[deps.WoodburyMatrices]]
deps = ["LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "248a7031b3da79a127f14e5dc5f417e26f9f6db7"
uuid = "efce3f68-66dc-5838-9240-27a6d6f5f9b6"
version = "1.1.0"

[[deps.XML2_jll]]
deps = ["Artifacts", "LazyJLLWrappers", "Libdl", "Libiconv_jll", "Zlib_jll"]
git-tree-sha1 = "23e76d5b9bfd8d95f4b33eab4ce964e724ce8534"
uuid = "02c8fc9c-b97f-50b9-bbe4-9be30ff0a78a"
version = "2.15.6"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "fa1ee5ad9fa54c034e5b076efb2040a271bfd891"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.5+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "e975c358830aa5e4b102417c6a966d2a0bdc1940"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.14+1"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "1a4a26870bf1e5d26cd585e38038d399d7e65706"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.8+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "75e00946e43621e09d431d9b95818ee751e6b2ef"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.2+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "a54cf54677c9f6eac0d97e9d757c233b56bc21b9"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.13+0"

[[deps.Xorg_libpciaccess_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "58972370b81423fc546c56a60ed1a009450177c3"
uuid = "a65dc6b1-eb27-53a1-bb3e-dea574b5389e"
version = "0.19.0+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.1+2"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "d8ddbe9d8bcde5bde9aa55c26020e6f53683fba6"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.6.0+1"

[[deps.aws_c_auth_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_cal_jll", "aws_c_http_jll", "aws_c_sdkutils_jll"]
git-tree-sha1 = "7945f94b714d20b55aee2510b511afee0ee17ad2"
uuid = "2b3700d1-4306-52e2-a478-c162f0c514be"
version = "1.0.1+0"

[[deps.aws_c_cal_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_common_jll"]
git-tree-sha1 = "60a8d3fafed6f7ed8b3114793885a03330aa8e51"
uuid = "70f11efc-bab2-57f1-b0f3-22aad4e67c4b"
version = "1.0.0+0"

[[deps.aws_c_common_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "f5ce8191ad02a5a4127d37ab5f474aee5cf91ad4"
uuid = "73048d1d-b8c4-5092-a58d-866c5e8d1e50"
version = "1.0.3+1"

[[deps.aws_c_compression_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_common_jll"]
git-tree-sha1 = "6efd591b9fae7919266d3b342a18a6e6280850f9"
uuid = "73a04cd5-f3d7-5bac-9290-e8adb709f224"
version = "1.0.0+1"

[[deps.aws_c_http_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_compression_jll", "aws_c_io_jll"]
git-tree-sha1 = "e4108b4a2201cb9987ddd36714fdcfd572d6bb24"
uuid = "3254fc65-9028-534d-aa9d-d76d128babc6"
version = "1.0.0+0"

[[deps.aws_c_io_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_cal_jll", "aws_c_common_jll", "s2n_tls_jll"]
git-tree-sha1 = "b816756403a8db80e32fc23a4a1aae240d2168ca"
uuid = "13c41daa-f319-5298-b5eb-5754e0170d52"
version = "1.0.0+0"

[[deps.aws_c_s3_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_auth_jll", "aws_c_common_jll", "aws_c_http_jll", "aws_checksums_jll", "s2n_tls_jll"]
git-tree-sha1 = "1ebf5d4fa9c5248c3c1066124ef41d06de05a03a"
uuid = "bd1f34fb-993f-5903-a121-aaf302eed6d4"
version = "1.3.1+0"

[[deps.aws_c_sdkutils_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_common_jll"]
git-tree-sha1 = "0162699e5aa99420f04a9606a9d7b38a872a81ee"
uuid = "1282aa60-004d-510b-9f52-12498d409daa"
version = "1.0.0+0"

[[deps.aws_checksums_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "aws_c_common_jll"]
git-tree-sha1 = "ee1f5427815c98355b0b0454b5fe79806ffdf935"
uuid = "b2a88e68-78e7-5e94-8c20-c02986ec140e"
version = "1.0.1+1"

[[deps.dlfcn_win32_jll]]
deps = ["Artifacts", "LazyJLLWrappers", "Libdl"]
git-tree-sha1 = "0893150d2766f258f4e3fc2d4a4aa7097414cceb"
uuid = "c4b69c83-5512-53e3-94e6-de98773c479f"
version = "1.4.3"

[[deps.isoband_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "802a93f12846faa41241459edbbd943e0789a4b3"
uuid = "9a68df92-36a6-505f-a73e-abb412b6bfb4"
version = "0.2.4+0"

[[deps.libaec_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "31e4c16405815484827f75a38fb7eb17432e72e3"
uuid = "477f73a3-ac25-53e9-8cc3-50b2fa2566f0"
version = "1.1.8+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "21e05cef1411bfe6b22a1ca8cbdc64a297d4b447"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.15.3+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "cb007192783c56d8249db4cf0e3495001edfe414"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.17.5+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.libdeflate_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "00a314f4499ea80a63b8d55f3c9576631f7e6904"
uuid = "46979653-d7f6-5232-b59e-dd310c4598de"
version = "1.27.0+0"

[[deps.libdrm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libpciaccess_jll"]
git-tree-sha1 = "28e57478e8a160d346a19c28b3fffb9273bcc9c2"
uuid = "8e53e030-5e6c-5a89-a30b-be5b7263a166"
version = "2.4.134+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "f4b5792967cc898b39fe56ef7c93e0075d2027f4"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "3.0.0+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "1fcd6cf05d23adab0b5ffc496d020537215751dc"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.59+1"

[[deps.libsixel_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "libpng_jll"]
git-tree-sha1 = "e067c8bae65bb40866552296a2d5b4dc65b8928f"
uuid = "075b6546-f08a-558a-be8f-8157d0f608a5"
version = "1.80.702+0"

[[deps.libva_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll", "Xorg_libXfixes_jll", "libdrm_jll"]
git-tree-sha1 = "21cbc8fc2ac0bb182ed461e556d9c062ae6a3164"
uuid = "9a156e7d-b971-5f62-b2c9-67348b8fb97c"
version = "2.24.1+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.libwebp_jll]]
deps = ["Artifacts", "Giflib_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libglvnd_jll", "Libtiff_jll", "libpng_jll"]
git-tree-sha1 = "52d3b9475133c3bc8c0a7f90f18bfc8cdb5a443a"
uuid = "c5f90fcd-3b7e-5836-afba-fc50a0988cb2"
version = "1.6.1+0"

[[deps.mpif_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "MPIABI_jll", "MPICH_jll", "MPIPreferences", "MPItrampoline_jll", "MicrosoftMPI_jll", "OpenMPI_jll", "TOML"]
git-tree-sha1 = "52e322f7a6d418576cdeb043dd2a7f7ad9a8abd0"
uuid = "9aeb927a-4695-514f-a259-621a69f20ec0"
version = "1.0.1+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.64.0+1"

[[deps.oneTBB_jll]]
deps = ["Artifacts", "JLLWrappers", "LazyArtifacts", "Libdl"]
git-tree-sha1 = "ed2d8d4ad96c03d3abe3382cdbbdea9489b63636"
uuid = "1317d2d5-d96f-522e-a858-c73665f53c3e"
version = "2023.1.0+0"

[[deps.p7zip_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.7.0+0"

[[deps.s2n_tls_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6f9611b1b99beb089154f19a4031579f3a818cbd"
uuid = "cddc5d3d-934d-5d3a-9747-62fc12ea3f48"
version = "1.7.12+0"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "259b60b03674ab6a9eb638ec31b8705762c4c31d"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10165.0.0+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "2157099b8ffffc130d5ebc67d38ea501b6101f97"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "4.2.0+0"
"""

# ╔═╡ Cell order:
# ╟─2f1bc155-258d-46a5-ba05-42d1aa5d450e
# ╟─2d7004e9-0037-4a1e-96d4-b57d9c626856
# ╟─17062998-a6db-4fc4-a07e-a605c909634d
# ╟─2eb3082a-7021-46d6-b22f-98edbd2f94b4
# ╟─450df96b-eaea-46e9-946e-8098fd0117e8
# ╟─33cbae7e-b04f-428d-a589-dd7d700bb3c1
# ╟─e92b74bd-dc07-492e-88b8-6fae3ea85923
# ╟─566de4b5-4f95-41cd-b4d1-f0db5e7749ff
# ╠═45a1c612-b96e-4b7d-86e3-bd3e0af8a568
# ╠═1d658eee-a4be-45c7-841a-e65360e4b7a3
# ╟─85b1cdac-a14a-48df-a98b-bdcf9543fc82
# ╟─6288007e-2b45-4a25-bb9a-40a2e0f03de7
# ╟─c08a6d31-ca77-4cb1-93fe-26d6e47e15eb
# ╠═924153a3-598f-4310-ad5a-a79218cb0255
# ╟─02f96305-a8b8-423a-8b57-617e3a4eaaf1
# ╟─53d234ad-19c6-46c0-b3bc-e3c7f430d431
# ╠═3d2fb6c9-6230-462e-8eaa-25a6c22caae7
# ╟─31b0474d-ead4-465a-b40b-e927ce5beaa5
# ╠═816d90f1-0a27-4fba-a5f1-f91eaf083ced
# ╟─1a29b1f3-90d8-4f92-be74-3002e3f9be88
# ╟─3cfea02f-502e-4229-acd4-0b20b1b0ee07
# ╠═262ae962-44c0-4f3b-b3c6-8b8e6c8f5a47
# ╟─21295e94-5008-4ec4-b748-4015794475d7
# ╠═f6b86cc8-5c29-4841-96f8-fa62d9953a8e
# ╟─6d5d29b2-bcc5-4c09-bfcf-e90a91dcf642
# ╠═d6cf24ab-86dc-4daa-83c0-65d9014a97ad
# ╟─05654e72-aa76-4494-a24e-077c3e9ee7a7
# ╟─69984513-624d-41d6-b941-c6c5ca91b922
# ╟─0a9c1839-5f7d-455c-8312-80bd67cd6118
# ╠═e0d9ef20-5099-4bfb-9921-7331a896e378
# ╟─ca1e13eb-3143-432c-961a-d8e1b9ff3bba
# ╟─4c6623ca-e976-4cd7-a90a-0e3c898b19e5
# ╟─318a92b8-44db-4c95-8bfe-921fb8ad2fcc
# ╟─9f29bf12-0a24-4bd2-817e-2855a4c1cbe8
# ╟─4ded1770-46e6-492d-ba3f-2293e394c3f6
# ╠═3f2edd73-a4e0-471c-945d-3166e06574e8
# ╟─2a8e7eb6-d74e-4a6f-a173-f35e60ab2139
# ╟─115d4bb1-387d-4914-aa6a-87d5faf472b5
# ╟─1bd0c761-929d-42cb-b50d-19fb4dee4333
# ╟─2a851eb0-c41a-44ce-8ddc-9e072f50aaf8
# ╟─2baac779-0e7d-4cf0-adf0-e341782447b4
# ╠═ef4a9833-8835-49eb-93f1-49366d95e693
# ╟─5e23a927-38c8-48e3-9348-603fc9e8a087
# ╠═caf9cdf3-fbd3-4303-98c5-9502de511f6e
# ╟─a88cf958-0783-48a0-bf2d-4a35d3e5cb3e
# ╠═3528372f-02ea-41d9-8f2e-e4ae0463169b
# ╟─da1295be-044e-4c4e-bb1c-1c561bf7790a
# ╟─2488983b-1565-4fd7-b66f-45bad822916f
# ╟─914815e7-6e30-464c-8772-a8cf8cb9cb1c
# ╟─addaacab-9adc-4f8d-abff-03d001cbd0ec
# ╟─03ad0b3b-6c65-44f3-b816-f5b9cc9588bf
# ╠═bbefd7f2-d1e8-463e-a5a2-ace9e98dc7b3
# ╟─7801b306-c1f4-4b64-a0c8-a17f99999c61
# ╟─4cb6c6be-d6d6-4d95-b562-80906f8d0d9b
# ╟─44b0e255-c9e3-4ee0-92c0-7e0e4b33174e
# ╟─40e71f2f-29d2-44c8-adfb-63a94a214e1c
# ╟─b3db522f-bd1e-4289-8307-bdc325790314
# ╟─d1a6bb53-a779-4b5c-8922-ff656e1f0d86
# ╠═4f5ba549-ba32-4a9b-bc6d-45eacc0bdc06
# ╟─6aa8bb08-88c7-4dce-9805-8f1f3bbbe30a
# ╟─7034379a-f671-4172-afeb-f3f924d7c51a
# ╟─19f1cadc-7808-4540-a6ef-581ffc899841
# ╠═753c2a64-cfc6-4dfc-a080-725bc89249df
# ╟─6fe2bff6-ab0c-4d2f-aab0-846bb25cc0ec
# ╟─d632b72a-57b5-4db7-80cf-e9b09b141cfd
# ╟─eb19c748-58a8-4d5e-b3b3-6b5d295c01c1
# ╠═b8a28b8a-de41-445d-b109-8ca763333fa3
# ╟─5cdef50a-22c4-426e-95e7-d5549efad694
# ╟─7c5ea117-7366-4384-bee8-bcbdd1308d79
# ╟─c0982987-d045-47ad-9bce-9a1423452563
# ╠═918123cd-e103-44e7-a547-76a3fe6781ae
# ╟─2422a7bb-90ce-4df4-add0-0602b1d18109
# ╠═60e62ae8-5056-4491-b77d-1facccc0f874
# ╟─b38031e4-6008-4b94-8008-06c0cecc792e
# ╟─a674fdf1-ba37-48fa-ab38-4a596807c071
# ╟─70018704-8b93-40d2-a021-8397651f05c3
# ╠═14bf9f04-fa03-41a2-9ea7-d5067d67634f
# ╟─16183df3-9838-405e-8634-77946ab50c3c
# ╟─a829e1d0-2d93-4cf1-bdbd-2568b69ef332
# ╟─c0b91ab7-56af-49ac-b1d6-78a7d3238211
# ╟─2290062b-8266-4914-9e39-451baef96db5
# ╟─efa6d633-74f7-495f-b63e-c1244df7988e
# ╟─9b8bb9a9-db83-4850-8526-1a95b78c51c1
# ╠═350b3583-3131-43d0-b4b6-40f51b12f06d
# ╟─080be113-1939-4e02-aaf1-b382c836349f
# ╠═a9f1d887-08a0-483c-9ae2-6a746d3fdac0
# ╟─81cc0cb6-50a0-46ae-a5a1-c5a52b481f24
# ╟─8cd5b034-77a5-4b1b-a94e-98abe1dd11e7
# ╟─e1b712bf-d0af-4d5b-9df1-a73e2c164b89
# ╟─a2b25605-11f2-4c60-9892-ba5f351c02a9
# ╟─94d383ad-6825-426a-8a54-49326a7aaf33
# ╟─12f20ab8-ffdc-4175-8dbf-26d4181a472d
# ╟─44463963-d561-4bad-b6a9-6dfc820eac29
# ╟─f3c6a63d-3978-4806-9431-916571249440
# ╟─fd83fa23-62b8-4a86-92d3-68399540eb86
# ╠═7f3c1709-35cf-4c40-9f8f-4204c803a59b
# ╟─c3f4078d-cef2-40c4-96e1-6b70f47b8bc9
# ╠═7a73680f-8603-4aa2-87d2-a210ff801350
# ╟─1192196e-9a77-45b8-afc8-85058830b9d4
# ╟─75770b78-c9c7-42b3-966d-19df66feb81c
# ╟─8e13fa39-b12a-4ccd-8f93-46f5607aff61
# ╟─10ecc633-5ab4-463a-8bcf-27cfce85863d
# ╟─364bae6d-9c32-4032-8aa5-60f806773331
# ╟─ec76b2e4-21f5-450c-892c-38c6c917bfa9
# ╠═fc254943-fb63-4f85-9ab8-8cd7a33ec6f4
# ╟─db2caaff-3c05-4686-9546-6de5afa68034
# ╟─a770d20d-eb37-4cb1-990b-7ebefc3412c7
# ╠═d9bc5bfc-24f6-4dcb-8a70-b24cb89cf3a5
# ╟─16512786-17b7-41fa-9bbf-d0abd775526b
# ╠═172bec7c-e2d7-4300-a2a3-8e1a59c76757
# ╟─074b6ffd-f10a-4421-bb55-fbc94f441c7d
# ╟─551a4788-f991-4d6b-9568-8f2f34413566
# ╟─0f74cb5b-9c2d-4b58-9bf3-74028750bf1c
# ╠═e5e148fb-676c-4d6d-86c1-4fec2ada1540
# ╟─bc97c742-88a2-4780-8ad6-0d46e65ffbce
# ╠═d2b5cda9-ce6b-4ab5-8115-eaebc4dcc244
# ╟─8e034340-7683-4df7-839b-5b291317b022
# ╠═cb43bb7d-300e-4f40-b662-601cfe4950bd
# ╟─dc930733-b22c-4096-929e-2750f2967813
# ╟─be396ed7-7a16-416e-ba8c-fa9cb6d33530
# ╟─5dc94031-f762-4475-a087-81890c7503e6
# ╟─023e77a4-a732-4866-8ed5-ad8e5c2fb1be
# ╟─8afbc939-458f-4805-a95c-cf4134edc051
# ╠═f078a7a5-50ea-482b-b680-a6f66d71deb9
# ╟─775daf9c-84f5-458e-a6d2-7c9c55e6da24
# ╟─d5b59156-8166-4a98-9ea4-7737cabe4312
# ╟─726e7a07-9f5e-4065-8088-cd81158f3734
# ╟─29e65c58-c105-41b4-abed-001017a136c4
# ╟─927cef0f-8565-4eae-bf16-915201311667
# ╟─77d8533e-56a6-42de-a9d5-4e2eca6ad911
# ╟─e74c70f4-cfe5-40ed-ab6a-d15ed98618f0
# ╟─b66aafd6-abf7-4c14-8731-72b1e5e13171
# ╟─75c695cd-0282-407d-a8bb-76d4765e3e64
# ╟─12fbcf7c-8c62-46e4-b3b5-84b1a6eecd0f
# ╟─4a774fe3-23e9-48d2-9e7c-4161e55fd58d
# ╟─d814426e-d004-42e7-b179-76458e5c1536
# ╟─6d7d266b-1514-496d-82fc-7e14f26421d0
# ╟─31fd2ca8-e134-41e1-b1b7-21a3eb7370ed
# ╟─577cc3d1-097c-486a-ad2d-23141f7b634f
# ╟─d675fa3a-aafd-4814-b638-3d7276c980fa
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
