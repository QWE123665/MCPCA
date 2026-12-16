# Writes {species}_data.csv (normalized expression, genes x cells) for make_data.py.
#
# Input: {species}_SCT_UMI_expression_matrix.RDS for human, chimp, gorilla, marmoset and rhesus:
# SCTransform-normalized snRNA-seq of the primate middle temporal gyrus (Jorstad et al. 2023,
# PMID 37824638), from the Gillis lab share
#   https://labshare.cshl.edu/shares/gillislab/resource/Primate_MTG_coexp/Great_Ape_Data/
# The Toronto mirror distributes the Jorstad et al. normalized matrices as {species}_MTG_data.rds
# (rename them to the pattern above):
#   https://cocoblast.ccbr.utoronto.ca/files/Primate_MTG_data/
# Each species is downsampled with Seurat's subset(downsample = 10000) and log-normalized.
#
# usage: Rscript make_species_csv.R /path/to/folder_with_RDS_files [output_folder]

library(SeuratObject)
library(Seurat)

args <- commandArgs(trailingOnly = TRUE)
rds_dir <- args[1]
out_dir <- if (length(args) > 1) args[2] else "."

for (species in c("human", "gorilla", "chimp", "marmoset", "rhesus")) {
  message("Processing: ", species)
  obj <- readRDS(file.path(rds_dir, paste0(species, "_SCT_UMI_expression_matrix.RDS")))
  obj <- NormalizeData(subset(x = obj, downsample = 10000))
  write.csv(as.data.frame(obj@assays$RNA@data), file.path(out_dir, paste0(species, "_data.csv")))
}
