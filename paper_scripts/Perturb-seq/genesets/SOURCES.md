# Reference gene sets

`perturbseq.ipynb` reads these six files from this folder. Download each to the file name shown.

| File | Database | Release | Download |
|---|---|---|---|
| `corum_humanComplexes.txt` | CORUM, human complexes | 5.3 (2026-04-14) | https://mips.helmholtz-muenchen.de/fastapi-corum/public/file/download_current_file?file_id=human&file_format=txt |
| `NCBI2Reactome_PE_Pathway.txt` | Reactome, NCBI gene to pathway (all species) | 97 | https://download.reactome.org/97/NCBI2Reactome_PE_Pathway.txt |
| `GO_Biological_Process_2025` | Enrichr library | GO_Biological_Process_2025 | https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2025 |
| `GWAS_Catalog_2025` | Enrichr library | GWAS_Catalog_2025 | https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GWAS_Catalog_2025 |
| `CellMarker_2024` | Enrichr library | CellMarker_2024 | https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=CellMarker_2024 |
| `all_data_10_11_25.tsv` | SIGNOR, complete dataset | October 2026 release plus 44 later-curated interactions | see below |

The CORUM, Reactome and Enrichr files at these links are byte-identical to the copies used for the paper. The CORUM link serves the current release; once a newer one appears, release 5.3 is listed under archived releases at https://mips.helmholtz-muenchen.de/corum/download.

**SIGNOR.** The paper used SIGNOR's "Complete Dataset" export (https://signor.uniroma2.it/downloads.php), which adds interactions curated after the latest quarterly release and changes over time, so that exact file cannot be downloaded again. The closest fixed release is https://signor.uniroma2.it/releases/Oct2026_release.txt: it contains a subset of the paper's interactions and yields 414 of the 418 SIGNOR links between Perturb-seq contexts.

```bash
cd genesets
curl -o corum_humanComplexes.txt "https://mips.helmholtz-muenchen.de/fastapi-corum/public/file/download_current_file?file_id=human&file_format=txt"
curl -o NCBI2Reactome_PE_Pathway.txt https://download.reactome.org/97/NCBI2Reactome_PE_Pathway.txt
for lib in GO_Biological_Process_2025 GWAS_Catalog_2025 CellMarker_2024; do
  curl -o "$lib" "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=$lib"
done
curl -o all_data_10_11_25.tsv https://signor.uniroma2.it/releases/Oct2026_release.txt
```
