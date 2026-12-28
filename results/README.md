# Reading the results

Run `python results/compare.py` from the repository root to recalculate the comparisons in the [report](../report/retinal-cell-typing.pdf). This uses only Python’s standard library. The tables contain aggregate scores. The original gene lists, cell measurements and fitted models are omitted, so these files reproduce the comparisons but cannot recreate the original fits.

## Human macula

[Voigt et al.](https://doi.org/10.1172/JCI205838) measured six donors with Xenium ([GSE318037](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE318037)). We simulated a panel change within this one study. Three donors supplied labels and 62 shared genes. The other three supplied unlabelled counts for those genes and 62 more. All sections from a donor stayed together.

[human-macula.csv](human-macula.csv) has one row per target donor and method configuration. Select both `method` and `reference_setting` to identify a configuration. The report focuses on four comparisons.

- **Shared-gene teacher** uses just the first classifier.
- **Seurat** with `joint inputs` finds anchors on the shared genes and weights them using principal components from all 124 target genes.
- **InSituType** with `RNA atlas, all panel genes` uses the [Human Retina Cell Atlas](https://cellxgene.cziscience.com/collections/4c6eaf5c-6d57-4c76-b1e9-60df8c655f1e). We could not rule out donor overlap between the atlas and the imaging study.
- **Spatial-ID** also uses target cell coordinates, with a separate graph for each section.

The other rows give the wider comparison. With joint inputs, CellTypist uses target clusters for voting, StabMap adds the RNA atlas to the imaging data and atlas-assisted fusion adds atlas scores to the model. The first comparison included 17 published configurations. Spatial-ID and both STAMapper configurations came later. These rows all reuse the same three donors.

The population columns repeat for every method. Count them once per donor. `extra_only_cells` includes all input cells with transcripts only in the additional genes, even those excluded from scoring. Of 40,722 input cells, 38,877 had an unambiguous label among the nine broad classes. The reference labels used the original full RNA panel.

## Mouse retina

The teacher learned from eight MERFISH retinas from [Nimkar et al.](https://doi.org/10.1016/j.neuron.2025.07.025) ([data](https://doi.org/10.5281/zenodo.16342107)). The target study by [Budoff and Poleg-Polsky](https://pubmed.ncbi.nlm.nih.gov/41452983/) used Xenium on one retina from each of five mice ([GSE311370](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311370)). The teacher used 19 shared genes. Each student used 22 additional genes. The study authors assigned ganglion cell subtypes with CuttleNet.

[mouse-xenium.csv](mouse-xenium.csv) gives one row per mouse. All 45 subtypes qualified in each mouse. The final column counts fits that reached the iteration limit, including fits used to select the penalty. We kept the predictions as planned. The effect on agreement is unknown.

## Scoring

We fitted a separate student in each target donor with five folds and seed `20261202`. The student learned from teacher probabilities, with no access to the target labels. The earlier human comparisons were already known when we tested this model. We locked the predictions before scoring them.

We counted an outside-class prediction or a missing call as a mismatch. Overall agreement is the percentage of eligible cells assigned their reference label. Balanced recall is the mean of the per-class recalls for classes with at least 20 eligible cells in that donor. We subtracted scores within each donor or mouse before taking the median. Columns ending in `_pp` give percentage points.

## Rebuild the report

After installing the model requirements, run these commands from the repository root. Matplotlib supplies the STIX fonts for the PDF.

```sh
python -m unittest discover -s tests
python -m pip install reportlab==4.4.9 matplotlib==3.11.2
python report/build_report.py
```
