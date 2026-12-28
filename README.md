# Retinal cell typing across gene panels

[Read the two-page report](report/retinal-cell-typing.pdf)

Suppose you have a retinal image with labelled rods, cones and other cell types. A new experiment measures some of the same genes and adds others. How do you use the extra genes if you’ve never seen them in a labelled cell?

We trained one classifier on the shared genes, then used its predictions to teach a second classifier about the extra genes in each new donor. We call the combined model **counts-and-depth**. Each classifier uses the mix of transcripts in a cell and the total number detected for its set of genes.

## Results

We simulated a panel change in one human macula study. We used three donors for training and tested on 38,877 cells from three other donors. With the same labelled images and target measurements, counts-and-depth matched more of the study’s labels than Seurat in each donor. InSituType had the highest recall when each qualifying cell type counted equally.

| Counts-and-depth compared with | Overall agreement | Equal-class recall |
| --- | ---: | ---: |
| Shared-gene classifier alone | +16.82 | +10.06 |
| Seurat | +5.62 | +11.00 |
| InSituType with an RNA atlas | +3.03 | −2.94 |
| Spatial-ID with cell positions | +5.26 | +17.22 |

The table shows median differences in percentage points across donors. Overall agreement counts each cell equally. Equal-class recall averages the recall of cell types with at least 20 eligible cells in that donor.

In a separate test on five mice, the extra genes helped in every mouse, but the model still matched only about one in three ganglion cell subtype labels. Both studies assigned labels from RNA. Agreement tells us how well the model reproduces those labels. Independent stains would give us a separate check on cell identity.

[Human scores](results/human-macula.csv) · [Mouse scores](results/mouse-xenium.csv) · [Data and calculations](results/README.md)

## Try it

Run the example on a CPU with Python 3.13. It uses seven invented cells.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python synthetic_example.py
python results/compare.py
```

Look at cells 6 and 7. Cell 6 has transcripts only from the extra genes, so only the second classifier can label it. Cell 7 has no transcripts in either set and gets no label.

To use your own counts, call `fit_teacher` on the labelled donors, then `call_target` once per new donor. Both take matrices with cells in rows and genes in columns. The [example](synthetic_example.py) shows the required labels, gene names and donor IDs.

[Model](cross_panel_cell_typing/model.py) · [Tests](tests/test_model.py)
