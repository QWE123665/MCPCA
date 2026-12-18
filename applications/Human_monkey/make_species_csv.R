# Writes {species}_data.csv (normalized expression, genes x cells) for make_data.py.
#
# Input, one file per species (human, chimp, gorilla, marmoset, rhesus): SCTransform-normalized
# snRNA-seq of the primate middle temporal gyrus (Jorstad et al. 2023, PMID 37824638), either
#   {species}_MTG_data.rds  from the Toronto mirror
#     https://cocoblast.ccbr.utoronto.ca/files/Primate_MTG_data/
#   {species}_SCT_UMI_expression_matrix.RDS  from the Gillis lab share (currently offline)
#     https://labshare.cshl.edu/shares/gillislab/resource/Primate_MTG_coexp/Great_Ape_Data/
# Marmoset uses all 11,034 nuclei of the 10x library bi005.temp.rxn1 (cell names start with it);
# the other species are downsampled with Seurat's subset(downsample = 10000). The counts are then
# log-normalized with NormalizeData.
# Needs Seurat >= 5; reads objects in both the Seurat v4 and v5 assay layouts.
#
# usage: Rscript make_species_csv.R RDS_DIR [OUT_DIR] [SPECIES ...]

library(SeuratObject)
library(Seurat)

args <- commandArgs(trailingOnly = TRUE)
rds_dir <- args[1]
out_dir <- if (length(args) > 1) args[2] else "."
species_list <- if (length(args) > 2) args[-(1:2)] else
  c("human", "gorilla", "chimp", "marmoset", "rhesus")

for (species in species_list) {
  message("Processing: ", species)
  candidates <- file.path(rds_dir, paste0(species, c("_SCT_UMI_expression_matrix.RDS", "_MTG_data.rds")))
  obj <- readRDS(candidates[file.exists(candidates)][1])
  if ("RNA" %in% Assays(obj)) DefaultAssay(obj) <- "RNA"
  obj <- if (species == "marmoset") {
    subset(obj, cells = grep("^bi005\\.temp\\.rxn1_", colnames(obj), value = TRUE))
  } else {
    subset(x = obj, downsample = 10000)
  }
  obj <- NormalizeData(obj)
  write.csv(as.data.frame(as.matrix(LayerData(obj, layer = "data"))),
            file.path(out_dir, paste0(species, "_data.csv")))
}
