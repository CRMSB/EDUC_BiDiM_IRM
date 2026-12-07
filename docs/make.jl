using EDUC_BiDiM_IRM
using Documenter, DocumenterVitepress

DocMeta.setdocmeta!(EDUC_BiDiM_IRM, :DocTestSetup, :(using EDUC_BiDiM_IRM); recursive=true)

makedocs(;
    modules=[EDUC_BiDiM_IRM],
    authors="aTrotier <a.trotier@gmail.com> and contributors",
    sitename="EDUC_BiDiM_IRM",
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/CRMSB/EDUC_BiDiM_IRM",
        devbranch = "main", # or master, trunk, ...
        devurl = "dev",
    ),
    pages=[
        "Course Overview" => ["General information" => "index.md",
        "Installation" => "1-2-installation.md",],
        "NMR/MRI simulation" => ["Bloch equation" => "2-1-bloch_equation.md",
                                    "EPG" => "2-2-EPG.md",
                                    "Slice Selection" => "2-3-slice_selection.md",],
        "MRI Reconstruction" => ["Basic Reconstruction" => "3-1-basic_reconstruction.md",
                                    "Advanced Reconstruction" => "3-2-advanced_reconstruction.md",
 				   "EPI Reconstruction" => "3-3-EPI.md",
                                    "Iterative reconstruction" => "3-4-iterative_reconstruction.md"],
        "Sequence programming" => ["Pulseq - Basics" => "4-1-pulseq_basic.md",
                                    "Practical - Gradient echo" => "4-1-pulseq_practical.md",
                                    "Simulation and reconstruction" => "4-3-simulation_reconstruction.md",
                                    "Homework - Multi-spin echo" => "4-2-mse_homework.md",
                                    "Practical - EPI" => "4-4-epi_practical.md",
                                    ],
                                    "Motion Artefacts" => ["Intra-scan motion" => "5-1-motion_correction.md"],

        ],
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/CRMSB/EDUC_BiDiM_IRM",
    target = joinpath(@__DIR__, "build"),
    branch = "gh-pages",
    devbranch = "main",
    push_preview = true,
)
