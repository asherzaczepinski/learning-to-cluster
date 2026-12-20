# Test 4: FROZEN dataset list and preprocessing (Dec 20 2026, committed before any download or run)

Real data only, labels are genuine groups (expert gating, cells sorted or genotyped before sequencing, human category,
physical class). None of these was used by this project before, nor by TabClustPFN's 44 real benchmarks or
Cluster-PFN (see CANDIDATES.md for exclusions and the reasons). The method, competitors and hypotheses are committed
separately (PREREGISTRATION.md) before any model or baseline is run on these data.

Rule for unobtainable data: if a dataset cannot be obtained or processed by the route below, it is dropped BEFORE any
model or baseline runs on any test-4 data, and the drop is recorded in DEVIATIONS.md with the reason.
Size: datasets with more than 20,000 points use one fixed random subset of 20,000 (numpy default_rng(4) on the row
order after the preprocessing below). Every processed dataset is saved as final4/data/<name>.npz (X float32, y int;
y = -1 only where stated) and its sha256 is written to final4/FROZEN_SHA256.txt before any model run.
Features: after the steps below, more than 16 features -> PCA to 16 (fit on that dataset), then z-score per feature
(as every earlier table).

## Kind 1: cytometry with manual gating (HDCytoData, Bioconductor; arcsinh cofactor 5, CyTOF)
| name | route | cells | label |
|---|---|---|---|
| levine32_H1 | HDCytoData::Levine_32dim_SE(), donor H1, the 32 protein markers | gated cells | population_id |
| levine13 | HDCytoData::Levine_13dim_SE(), the 13 markers | gated cells | population_id |
| samusik01 | HDCytoData::Samusik_01_SE(), the 39 markers | gated cells | population_id |
Primary: gated cells only (as in Weber & Robinson 2016). Secondary (reported, not a hypothesis): all cells, with
"unassigned" as its own group. FlowCAP-I and the FlowSOM example are NOT included (FlowRepository could not be
reached in the source check; FlowJo workspace parsing adds a fragile dependency).

## Kind 2: single-cell RNA-seq, labels independent of clustering
| name | route | label |
|---|---|---|
| zhengmix4eq | DuoClustering2018::sce_full_Zhengmix4eq() | phenoid (cells purified before sequencing) |
| koh2016 | DuoClustering2018::sce_full_Koh() | phenoid (purified differentiation populations) |
| kolodziejczyk | scRNAseq::KolodziejczykESCData() | culture condition |
| cellbench3 | sc_mixology data/sincell_with_class.RData: sce_sc_10x_qc, sce_sc_CELseq2_qc, sce_sc_Dropseq_qc pooled | cell_line_demuxlet (SNP genotype) |
| cellbench5 | sc_mixology data/sincell_with_class_5cl.RData: sce_sc_10x_5cl_qc | cell_line_demuxlet |
Preprocessing: counts -> scale each cell to 10,000 -> log1p -> the 2,000 genes with the highest variance of the log
values -> PCA to 16. cellbench3 pools three platforms of the same three cell lines (one dataset, so the shared cell
lines are not counted three times); cellbench3 and cellbench5 form one family.

## Kind 3: image embeddings (open_clip ViT-L-14, pretrained="openai", image features, L2-normalised)
| name | route | images |
|---|---|---|
| cifar10 | cifar-10-python.tar.gz, test batch | 10,000 |
| stl10 | stl10_binary.tar.gz, labelled train + test | 13,000 |
| imagenette | imagenette2.tgz (full size), train + val | ~13,394 |
| eurosat | EuroSAT RGB (zenodo record 7711810) | 27,000 -> 20,000 |
| pets | Oxford-IIIT Pet (breeds, 37) | ~7,349 |
| coil20 | COIL-20 processed (coil-20-proc.zip) | 1,440 |
stl10 and imagenette are both ImageNet-derived and form one family.

## Kind 4: text embeddings (sentence-transformers all-mpnet-base-v2, L2-normalised)
| name | route | texts |
|---|---|---|
| agnews | HF fancyzhx/ag_news, test split | 7,600 |
| stackoverflow | short-text-clustering-enhancement data (SCCL StackOverflow) | 20,000 |
| bbcnews | mlg.ucd.ie bbc-fulltext.zip | 2,225 |
| dbpedia | HF fancyzhx/dbpedia_14, test split | 70,000 -> 20,000 |
| searchsnippets | short-text-clustering-enhancement data (SearchSnippets) | 12,340 |

## Kind 5: real tables
| name | route | rows |
|---|---|---|
| pendigits | UCI 81, train + test, 16 features | 10,992 |
| optdigits | UCI 80, train + test, 64 features | 5,620 |
| usps | libsvm usps.bz2 + usps.t.bz2, 256 pixels | 9,298 |
pendigits, optdigits and usps (all handwritten digits) form one family.

## Families for the paired bootstrap
Each dataset is its own family except: {cellbench3, cellbench5}, {stl10, imagenette}, {pendigits, optdigits, usps}.
Kind (1-5) is reported as a secondary breakdown.
