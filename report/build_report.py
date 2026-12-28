"""Build the two-page report with python report/build_report.py (ReportLab 4.4.9).

Fonts: STIX General from Matplotlib 3.11.2.
Inputs: results/human-macula.csv and results/mouse-xenium.csv via results/compare.py.
Statistics: paired differences by donor or mouse on all eligible cells. Equal-class
recall requires 20 eligible cells per class per donor. No tests or FDR family.
"""
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from statistics import median

from matplotlib import get_data_path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
from compare import (COMPARATORS, METRICS, MODEL, human_differences, human_scores,
                     mouse_differences, mouse_scores)


WIDTH, HEIGHT = 612, 792
MARGIN, GAP = 46, 20
TEXT = WIDTH - 2 * MARGIN
COL = (TEXT - GAP) / 2
RIGHT = MARGIN + COL + GAP
ROMAN, BOLD, ITALIC = "STIX", "STIX-Bold", "STIX-Italic"
REPO = "https://github.com/RobertAris/cross-panel-cell-typing"


def register_fonts():
    font_dir = Path(get_data_path()) / "fonts" / "ttf"
    for name, suffix in [(ROMAN, ""), (BOLD, "Bol"), (ITALIC, "Italic"), ("STIX-BoldItalic", "BolIta")]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / f"STIXGeneral{suffix}.ttf")))
    pdfmetrics.registerFontFamily(ROMAN, normal=ROMAN, bold=BOLD, italic=ITALIC,
                                 boldItalic="STIX-BoldItalic")


class Column:
    """Place a column of typeset paragraphs using distances from the page top."""

    def __init__(self, pdf, x, top, width=COL):
        self.pdf, self.x, self.top, self.width = pdf, x, top, width

    def text(self, copy, size=10.4, leading=12.4, after=5, align=TA_JUSTIFY):
        style = ParagraphStyle("paper", fontName=ROMAN, fontSize=size, leading=leading,
                               alignment=align, splitLongWords=False)
        para = Paragraph(copy, style)
        _, height = para.wrap(self.width, HEIGHT)
        self.top += height
        para.drawOn(self.pdf, self.x, HEIGHT - self.top)
        self.top += after

    def section(self, title):
        self.top += 5
        self.text(f"<b>{title}</b>", 12.2, 14.5, 6, 0)

    def sub(self, title):
        self.top += 2
        self.text(f"<i>{title}</i>", 11, 13, 4, 0)

    def equation(self, expression, number):
        self.top += 1
        self.pdf.setFont(ROMAN, 10)
        self.pdf.drawRightString(self.x + self.width, HEIGHT - self.top - 10.7, f"({number})")
        self.text(expression, 11.5, 15, 6, TA_CENTER)

    def check(self):
        if self.top > HEIGHT - 45:
            raise ValueError(f"Column ends at {self.top:.1f} pt. Shorten this page.")


def label(pdf, x, top, text, size, face=ROMAN, alignment="center"):
    pdf.setFont(face, size)
    draw = {"left": pdf.drawString, "center": pdf.drawCentredString,
            "right": pdf.drawRightString}[alignment]
    draw(x, HEIGHT - top, text)


def rule(pdf, x1, x2, top, thickness=0.55):
    pdf.setLineWidth(thickness)
    pdf.line(x1, HEIGHT - top, x2, HEIGHT - top)


def mark(pdf, x, y, donor):
    pdf.setLineWidth(0.85)
    if donor == 1:
        pdf.circle(x, y, 2.45, fill=1)
    elif donor == 2:
        pdf.circle(x, y, 2.65, fill=0)
    else:
        pdf.rect(x - 2.1, y - 2.1, 4.2, 4.2, fill=1)


def figure(pdf, groups):
    """Plot each paired difference, with a common axis for both endpoints."""
    for i, metric in enumerate(METRICS):
        start = (MARGIN, RIGHT)[i]
        label(pdf, start + COL / 2, 44, ("(a) Overall agreement", "(b) Equal-class recall")[i], 11, BOLD)
        x0, x1 = start + 54, start + COL - 36

        def scale(value):
            return x0 + (float(value) + 5) * (x1 - x0) / 30

        for tick in range(-5, 26, 5):
            x = scale(tick)
            pdf.setStrokeGray(0.25 if tick == 0 else 0.83)
            pdf.setLineWidth(0.8 if tick == 0 else 0.35)
            pdf.line(x, HEIGHT - 59, x, HEIGHT - 158)
            label(pdf, x, 169, str(tick), 8.5)
        pdf.setStrokeGray(0)
        rule(pdf, x0, x1, 158)
        label(pdf, start + COL, 59, "Median", 8.4, ITALIC, "right")
        for j, (name, key) in enumerate(COMPARATORS.items()):
            mid = 70 + 24 * j
            values = human_differences(groups, key, metric)
            label(pdf, start, mid + 3, name, 9.5, ROMAN, "left")
            for donor, value in enumerate(values, 1):
                if not -5 <= value <= 25:
                    raise ValueError("Difference outside plot range")
                mark(pdf, scale(value), HEIGHT - mid + (2 - donor) * 6.4, donor)
            label(pdf, start + COL, mid + 3, f"{median(values):+.2f}".replace("-", "−"), 9.7, BOLD, "right")
    for donor in (1, 2, 3):
        x = WIDTH / 2 - 84 + 64 * (donor - 1)
        mark(pdf, x, HEIGHT - 184, donor)
        label(pdf, x + 7, 187, f"Donor {donor}", 9.3, ROMAN, "left")
    caption = Column(pdf, MARGIN, 195, TEXT)
    caption.text("<b>Figure 1.</b> Differences in agreement with the original human cell labels, in percentage points. "
                 "Each symbol represents one donor. Values to the right of zero favour counts-and-depth. "
                 "The median in each row summarises the three within-donor differences.",
                 9.4, 11.3, 5)
    return caption.top


def table(col, groups):
    col.text("<b>Table 1.</b> Percentage of cells in each donor that received the same label "
             "as in the original human macula study.", 9.4, 11.3, 5)
    x, y, pdf = col.x, col.top, col.pdf
    rule(pdf, x, x + COL, y, 0.9)
    stops = (x + 1, x + 60, x + 108, x + 155, x + COL - 1)
    for i, row in enumerate([None] + groups):
        if row is None:
            cells = ("Donor", "Cells", "Teacher", "Seurat", "Counts-and-depth")
        else:
            rates = [Decimal(row[key]["overall_percent"])
                     for key in (COMPARATORS["Teacher"], COMPARATORS["Seurat"], MODEL)]
            cells = (str(i), f"{int(row[MODEL]['eligible_cells']):,}", *(f"{v:.2f}%" for v in rates))
        for j, value in enumerate(cells):
            label(pdf, stops[j], y + 11 + i * 15, value, 9.5,
                  BOLD if i == 0 else ROMAN, "left" if j == 0 else "right")
    rule(pdf, x, x + COL, y + 15)
    rule(pdf, x, x + COL, y + 61, 0.9)
    col.top = y + 70


def first_page(pdf, groups):
    rows = [g[MODEL] for g in groups]
    total, eligible, extra = (sum(int(r[field]) for r in rows) for field in
                              ("input_cells", "eligible_cells", "extra_only_cells"))
    overall = median(human_differences(groups, COMPARATORS["Seurat"], "overall"))
    label(pdf, WIDTH / 2, 52, "Retinal Cell Typing Across Gene Panels", 19, BOLD)
    label(pdf, WIDTH / 2, 75, "Robert Jahnke", 11.4)
    label(pdf, WIDTH / 2, 90, "Cheng Lab, University of Pennsylvania", 10.5)
    label(pdf, WIDTH / 2, 104, "Research supervision: Prof. Yuyan Cheng", 10.1, ITALIC)
    label(pdf, WIDTH / 2, 118, "Project report, December 2026", 10.1, ITALIC)
    abstract = Column(pdf, MARGIN + 15, 134, TEXT - 30)
    abstract.text("<b>Abstract</b>", 11.3, 13, 4, TA_CENTER)
    teacher_gain = median(human_differences(groups, COMPARATORS["Teacher"], "overall"))
    abstract.text(
        "We developed <i>counts-and-depth</i> to identify retinal cells when an imaging panel changes. "
        "One classifier predicts cell types from the genes the two panels share. A second learns to "
        "recognise those types from the added genes, using the first classifier’s predictions as "
        "training labels. We simulated a panel change in the human macula. Agreement with the original "
        "RNA labels improved in all three test donors. The median gain was "
        f"{teacher_gain:.2f} percentage points over a classifier using the shared genes alone and "
        f"{overall:.2f} points over Seurat with the same inputs. "
        "In a separate test across imaging platforms, adding the second classifier improved agreement "
        "with ganglion cell subtype labels in all five mice.",
        10.2, 12.3, 10)

    left = Column(pdf, MARGIN, abstract.top)
    left.section("1. Why the extra genes matter")
    left.text(
        "A Xenium image shows where individual RNA molecules were detected in a tissue section. "
        "The lab chooses a panel of genes to measure before imaging. If the panel changes, "
        "an easy way to compare old and new images is to keep just the genes they share.")
    left.text(
        "We tried this with images of the human macula from Voigt et al. [1]. We kept 62 genes "
        "and the cell labels for three donors. For three other donors, we hid the labels and "
        "kept the same 62 genes plus 62 more, as if the lab had expanded its panel.")
    left.text(
        f"In {extra:,} of the {total:,} cells from these three donors, every transcript detected "
        "on the expanded panel came from the extra genes. A rod and a cone in this group "
        "would look identical to a classifier using the shared genes. Both would give it "
        "a row of 62 zeros.")
    left.text(
        "Other cells in the same tissue had transcripts from both sets of genes. We could use "
        "the shared genes to pick out likely rods, for example, and see which of the extra "
        "genes they expressed. We could then look for that pattern in cells with no counts "
        "on the original panel.")

    left.section("2. Counts-and-depth")
    left.sub("2.1. The shared genes")
    left.text(
        "A cell with two transcripts can have the same proportions as a cell with twenty. "
        "To keep that distinction, we used both the relative count of each gene and the total "
        "count, or <i>depth</i>. For counts <i>x</i> with total <i>d</i>, the features are")
    left.equation(
        "log(1 + 100<i>x</i><sub rise='2.4' size='7.5'>g</sub> / max(<i>d</i>, 1)), &nbsp; log(1 + <i>d</i>).", 1)
    left.text(
        "We fitted a multinomial logistic regression, the <i>teacher</i>, to cells with a clear label "
        "and at least one transcript from the shared genes. It estimates the probability of each type. "
        "We held out one donor at a time to choose the regularisation strength and the temperature "
        "that rescales the scores. We then refitted the teacher on all three reference donors.")

    right = Column(pdf, RIGHT, abstract.top)
    right.sub("2.2. The additional genes")
    right.text(
        "For each new retina we fitted a second logistic regression, the <i>student</i>. "
        "It uses the same features as the teacher, calculated on the extra genes alone.")
    right.text(
        "The student learns from the teacher’s full set of probabilities. If a cell could be "
        "a rod or a cone, both probabilities contribute to the fit.")
    right.text(
        "We split cells with shared transcripts into five groups. We trained on four groups and "
        "predicted the fifth, taking each group in turn. We chose the penalty with the lowest "
        "mean cross-entropy against the teacher on held-out cells.")

    right.sub("2.3. Combining the two predictions")
    right.text(
        "Given the teacher’s probability <i>p</i><sub rise='2.4' size='7.5'>k</sub> "
        "and the student’s probability <i>q</i><sub rise='2.4' size='7.5'>k</sub>, "
        "we chose the cell type <i>k</i> with the highest score")
    right.equation(
        "<i>s</i><sub rise='2.4' size='7.5'>k</sub> = log <i>p</i><sub rise='2.4' size='7.5'>k</sub> + log <i>q</i><sub rise='2.4' size='7.5'>k</sub> "
        "− log <i>π</i><sub rise='2.4' size='7.5'>k</sub>.", 2)
    right.text(
        "Both classifiers tend to favour common types. We adjusted for this using "
        "<i>π</i><sub rise='2.4' size='7.5'>k</sub>, the mean teacher probability for "
        "type <i>k</i> among cells with shared transcripts in that retina.")
    right.text(
        f"For the {extra:,} cells with counts only on the extra genes, we used the student alone. "
        "We refitted it on all cells with shared transcripts from the same donor. Cells with "
        "no counts on either panel received no label.")

    right.section("3. Measuring agreement")
    right.text(
        "Voigt et al. labelled cells using the full RNA panel. We scored each method on the same "
        f"{eligible:,} cells with an unambiguous label in one of nine classes. A missing label "
        "or a prediction outside those classes counted as a mismatch.")
    right.text(
        "Overall agreement is the fraction of cells that received their original label. "
        "For equal-class recall, we calculated this fraction within each class and averaged "
        "over the eight classes with at least 20 eligible cells in the donor.")
    right.text(
        "We locked the predictions before scoring them, having seen earlier comparisons on these donors.")
    return left, right


def second_page(pdf, groups, mice):
    top = figure(pdf, groups)
    left = Column(pdf, MARGIN, top)
    right = Column(pdf, RIGHT, top)
    donor = groups[1]
    published = [key for key in groups[0] if key[0] not in
                 {MODEL[0], COMPARATORS["Teacher"][0], "Atlas-assisted fusion"}]
    if not all(Decimal(g[MODEL]["overall_percent"]) > Decimal(g[k]["overall_percent"])
               for g in groups for k in published):
        raise ValueError("Check the overall ranking against the donor table")
    teacher = Decimal(donor[COMPARATORS["Teacher"]]["overall_percent"])
    combined = Decimal(donor[MODEL]["overall_percent"])
    seurat = [median(human_differences(groups, COMPARATORS["Seurat"], m)) for m in METRICS]
    atlas, recall = [median(human_differences(groups, COMPARATORS["InSituType"], m))
                     for m in METRICS]
    left.section("4. Results")
    left.sub("4.1. Human macula")
    left.text(
        "Adding the student improved agreement most in donor 2, "
        f"from {teacher:.2f}% to {combined:.2f}% (Table 1). The student could assign a label to "
        "a cell the teacher had skipped. It could also change an existing prediction if the "
        "extra genes favoured another cell type.")
    table(left, groups)
    left.text(
        "For a direct comparison, we gave Seurat [2] the same labelled images and the same "
        "measurements from the new donors. Seurat matched cells using the shared genes and "
        "weighted those matches using all 124 genes. Counts-and-depth scored higher in all three "
        f"donors, by a median of {seurat[0]:.2f} points overall and {seurat[1]:.2f} points in equal-class recall.")
    left.text(
        f"In total, we tested {len(published)} configurations of published methods, including Spatial-ID "
        "[3], which also used cell positions within each section. Counts-and-depth matched more "
        "labels overall than any of these methods in each donor.")
    left.text(
        "InSituType [4] came closest overall with a retinal RNA atlas (Figure 1). The median "
        f"difference was {atlas:.2f} points in favour of counts-and-depth. When we gave each class "
        f"equal weight, InSituType led by {abs(recall):.2f} points. We could not verify whether the "
        "atlas and imaging study shared any donors.")

    left.sub("4.2. Mouse ganglion cells")
    left.text(
        "Two mouse studies let us test a change of panel across laboratories. We trained the teacher "
        "on eight retinas imaged with MERFISH [5] and applied it to one retina from each of five "
        "mice imaged with Xenium [6]. We used 19 shared genes for the teacher and 22 additional "
        "genes for the student.")

    overall, balanced = [median(mouse_differences(mice, m)) for m in METRICS]
    rates = [Decimal(r["student_overall_percent"]) for r in mice]
    warnings = sum(int(r["fits_at_iteration_limit"]) for r in mice)
    right.text(
        f"Here the task was to distinguish {mice[0]['qualifying_subtypes']} subtypes among "
        f"{sum(int(r['eligible_cells']) for r in mice):,} ganglion cells. Counts-and-depth matched "
        f"{min(rates):.2f}% to {max(rates):.2f}% of the authors’ CuttleNet labels per mouse. "
        "It improved on the teacher in every mouse, by a median of "
        f"{overall:.2f} points overall and {balanced:.2f} points when each subtype counted equally.")
    right.text(
        f"Across four mice, {warnings} student fits reached the iteration limit, including fits "
        "used for tuning. We kept all predictions as planned.")

    right.section("5. Discussion")
    right.text(
        "A lab that adds genes to its panel can keep the teacher it trained on earlier images. "
        "Each new retina supplies the examples needed to fit its own student, so the lab can "
        "use the added genes without labelling the new image by hand.")
    right.text(
        "The comparison with InSituType shows why the choice of score matters. In a section "
        "with many more rods than cones, a small gain in rod recall could outweigh a much larger "
        "drop in cone recall. Equal-class recall gives the two types the same weight.")
    right.text(
        "The extra genes helped in all five mice, even though the two labs used different imaging "
        "platforms. We would next try transferring labels between two human studies that used "
        "different panels.")
    right.text(
        "Both sets of reference labels came from RNA. "
        "Staining the same cells for protein markers would give a second way to check their "
        "identity. We would start with the cells for which the shared genes gave a row of zeros.")
    right.section("Code and data")
    right.text(f'<link href="{REPO}">github.com/RobertAris/cross-panel-cell-typing</link>', 9.7, 11, 3, 0)
    right.section("References")
    links = [
        ("Voigt et al. Human macula Xenium, GSE318037.", "https://doi.org/10.1172/JCI205838"),
        ("Stuart et al. Seurat label transfer. Cell, 2019.", "https://doi.org/10.1016/j.cell.2019.05.031"),
        ("Shen et al. Spatial-ID. Nature Communications, 2022.", "https://doi.org/10.1038/s41467-022-35288-0"),
        ("Danaher et al. InSituType. bioRxiv, 2022.", "https://doi.org/10.1101/2022.10.19.512902"),
        ("Nimkar et al. Retinal flatmounts. Neuron, 2025.", "https://doi.org/10.1016/j.neuron.2025.07.025"),
        ("Budoff and Poleg-Polsky. Mouse retina, GSE311370.", "https://pubmed.ncbi.nlm.nih.gov/41452983/"),
    ]
    for i, (title, url) in enumerate(links, 1):
        right.text(f'[{i}] <link href="{url}">{title}</link>', 9.15, 10.5, 2, 0)
    return left, right


def main():
    # Keep rebuilds reproducible and date the document to the project release.
    release = datetime(2026, 12, 28, tzinfo=timezone.utc)
    os.environ.setdefault("SOURCE_DATE_EPOCH", str(int(release.timestamp())))
    register_fonts()
    groups, mice = human_scores(), mouse_scores()
    pdf = Canvas(str(Path(__file__).with_name("retinal-cell-typing.pdf")),
                 pagesize=(WIDTH, HEIGHT), invariant=True, pageCompression=True)
    pdf.setTitle("Retinal Cell Typing Across Gene Panels")
    pdf.setAuthor("Robert Jahnke")
    pdf.setCreator("Robert Jahnke")
    pdf.setSubject("Transfer of retinal cell labels between imaging panels")
    for page in (1, 2):
        columns = first_page(pdf, groups) if page == 1 else second_page(pdf, groups, mice)
        for column in columns:
            column.check()
        label(pdf, WIDTH / 2, HEIGHT - 23, str(page), 9.5)
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    main()
