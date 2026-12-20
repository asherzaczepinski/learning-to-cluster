# Test 4 (pre-registered, real data): candidate datasets (DRAFT, Dec 20 2026; nothing downloaded or run yet)

Goal: many REAL datasets whose labels are genuine groups (expert gating, physical sorting, genotype, human category),
none used before by this project, by TabClustPFN's 44 real benchmarks, or by Cluster-PFN. Source research: a web
check of every source (download links / package manifests), Dec 20. To be frozen (with preprocessing) in a commit
before any model or baseline runs on them.

## Families and datasets (proposed core)
1. Cytometry, manual gating (HDCytoData / FlowSOM / FlowRepository FlowCAP-I):
   Levine_32dim (donor H1 only), Levine_13dim, Samusik_01, FlowSOM example 68983 (+ gating.wsp),
   FlowCAP-I ND / GvHD / HSCT: 1 fixed sample each (sample choice by seed, written here before download).
2. scRNA-seq, labels independent of clustering:
   Zhengmix4eq (DuoClustering2018), Koh 2016, Kolodziejczyk 2015 mESC (scRNAseq), CellBench sc_10x, sc_celseq2,
   sc_10x_5cl (sc_mixology, SNP-demultiplexed).
3. Image embeddings (one fixed encoder, e.g. CLIP ViT-L/14 or DINOv2 ViT-B/14, chosen before download):
   CIFAR-10 (test split), STL-10 (labeled), Imagenette, EuroSAT RGB, Oxford-IIIT Pets, USPS, COIL-20.
4. Text embeddings (one fixed sentence encoder): AG News (8,000 fixed subset), StackOverflow (SCCL), BBC News,
   DBpedia-14 (fixed subset), SearchSnippets.
5. Real tables: pendigits (UCI 81), optdigits (UCI 80).

## Rules to fix before any run (draft)
- Cytometry: arcsinh (cofactor 5 CyTOF, 150 flow); score gated cells only AND, secondary, all cells with
  "unassigned" as its own group (both reported).
- scRNA-seq: log-normalise, 2,000 highly variable genes, PCA to 16.
- Embeddings: L2-normalised, PCA to 16; encoder name + checkpoint fixed here.
- Large sets: one fixed random subset of at most 20,000 points (seeded), as in the size test.
- Family weighting + paired bootstrap over families, as in tests 2 and 3.
- Leak check (realpool/leak_check.py + name / value hashes) against the training pool and all earlier dev/test data.

## Excluded (overlap or circular labels)
TabClustPFN's real sets (incl. penguins, seeds, UCI banknote, vertebral column, satimage, segment, letter, vowel,
zoo, pima, mfeat-*), Cluster-PFN's TCGA / GWAS sets and Old Faithful, Gagolewski v1, Barton, ELKI, every earlier
test/dev set. Circular labels: Bodenmiller_BCR_XL, Baron, Muraro, Zeisel, Tabula Muris cell_ontology_class.
Weak structure (secondary at most): Nilsson/Mosmann rare, cell-cycle sets, Imagewoof, CIFAR-100-20, HAR.
