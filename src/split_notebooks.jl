# Split a Pluto notebook containing an exercise and its solution into two notebooks.
#
# Adapted from PlutoSplitter.jl (https://github.com/jusack/PlutoSplitter.jl,
# MIT License, Copyright 2025 Bruno Ploumhans) for Pluto 1.x.
#
# Usage (from the repository root):
#   julia --project=docs src/split_notebooks.jl examples/pluto-X-Y-name_src.jl [--export] [--publish]
#
#   examples/pluto-X-Y-name_src.jl  →  examples/pluto-X-Y-name.jl   (exercise)
#                                      examples/pluto-X-Yb-name.jl  (solution)
#   --export  : also export the two notebooks to HTML (PlutoSliderServer, slow)
#   --publish : also copy the .jl and .html files to docs/src/public/pluto/ (implies --export)
#
# Markup of the source notebook: on the FIRST line of a cell
#   # split: statement          exercise only   (the cell must be DISABLED in the source)
#   # split: solution           solution only   (enabled in the source)
#   # split: statement,folded   same, for a cell whose code is hidden (folded)
#   # split: solution,folded
# Untagged cells are kept in both notebooks. The source notebook therefore runs the solution.

using PlutoSliderServer
const Pluto = PlutoSliderServer.Pluto

const SPLIT_REGEX = r"^#\s*split:\s*(.*)\n"
const SPLIT_REGEX_MULTILINE = r"^#\s*split:\s*(.*)$"m

"Kind (\"statement\" / \"solution\") and folding of the split tag of a cell, or `nothing`"
function parse_split_tag(code::AbstractString)
	m = match(SPLIT_REGEX, code)
	if isnothing(m)
		occursin(SPLIT_REGEX_MULTILINE, code) && error("split: tag should be on the first line of the cell:\n$code")
		return nothing
	end
	tag = strip(m.captures[1])
	tag in ("statement", "solution", "statement,folded", "solution,folded") ||
		error("Unknown split: tag `$tag` in the cell:\n$code")
	kind, folded = split(tag * ",", ",")[1], endswith(tag, ",folded")
	return (kind=String(kind), folded=folded)
end

"Check the tags of the source notebook (folding, statement cells disabled) and return the tagged cells"
function check_source(nb)
	tagged = Dict{Base.UUID,String}()
	for cell in nb.cells
		tag = parse_split_tag(cell.code)
		isnothing(tag) && continue
		tag.folded == cell.code_folded ||
			error("The folding of the cell does not match its tag (`,folded`):\n$(cell.code)")
		if tag.kind == "statement" && !Pluto.is_disabled(cell)
			error("A statement cell must be disabled in the source notebook (only the solution runs):\n$(cell.code)")
		end
		tagged[cell.cell_id] = tag.kind
	end
	isempty(tagged) && @warn "No `# split:` tag found: the two notebooks will be identical."
	return tagged
end

"Write the `kind` (\"statement\" or \"solution\") version of the source notebook `src` to `dst`"
function write_version(src, dst, kind)
	nb = Pluto.load_notebook_nobackup(src)
	tagged = check_source(nb)
	for id in copy(nb.cell_order)
		haskey(tagged, id) || continue
		if tagged[id] == kind
			cell = nb.cells_dict[id]
			Pluto.set_disabled(cell, false)
			cell.code = replace(cell.code, SPLIT_REGEX => "")
		else
			filter!(!=(id), nb.cell_order)
			delete!(nb.cells_dict, id)
		end
	end
	Pluto.save_notebook(nb, dst)
	n = count(==(kind), values(tagged))
	@info "$(kind) → $(dst) ($(length(nb.cell_order)) cells, $(n) specific cells)"
	return dst
end

"Names of the exercise and solution notebooks for a source `pluto-X-Y-name_src.jl`"
function output_names(src)
	dir, file = splitdir(src)
	m = match(r"^(pluto-\d+-\d+)(-.+)_src\.jl$", file)
	isnothing(m) && error("The source notebook must be named `pluto-X-Y-name_src.jl` (got `$file`).")
	return joinpath(dir, m[1] * m[2] * ".jl"), joinpath(dir, m[1] * "b" * m[2] * ".jl")
end

function main(args)
	files = filter(a -> !startswith(a, "--"), args)
	publish = "--publish" in args
	export_html = publish || "--export" in args
	isempty(files) && error("usage: julia --project=docs src/split_notebooks.jl examples/pluto-X-Y-name_src.jl [--export] [--publish]")
	for src in files
		ex, sol = output_names(src)
		outputs = [write_version(src, ex, "statement"), write_version(src, sol, "solution")]
		export_html || continue
		for f in outputs
			PlutoSliderServer.export_notebook(f)
		end
		publish || continue
		pub = joinpath(@__DIR__, "..", "docs", "src", "public", "pluto")
		for f in outputs, ext in (".jl", ".html")
			g = splitext(f)[1] * ext
			cp(g, joinpath(pub, basename(g)); force=true)
			@info "copied $(basename(g)) → docs/src/public/pluto/"
		end
	end
end

main(ARGS)
