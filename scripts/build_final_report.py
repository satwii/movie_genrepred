from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Movie_Genre_Prediction_Project_Report.docx"
OUTPUT = ROOT / "CineSense_Final_Project_Report.docx"
PLOTS = ROOT / "artifacts" / "results" / "plots"


def replace_paragraph(paragraph, text):
    for run in paragraph.runs:
        run.text = ""
    run = paragraph.runs[0] if paragraph.runs else paragraph.add_run()
    run.text = text


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    tr_pr.append(element)


def style_table(table, widths=None):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    repeat_header(table.rows[0])
    for idx, cell in enumerate(table.rows[0].cells):
        shade(cell, "1F4E78")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.size = Pt(8.5)
        if widths:
            cell.width = Inches(widths[idx])
    for row_idx, row in enumerate(table.rows[1:], start=1):
        if row_idx % 2 == 0:
            for cell in row.cells:
                shade(cell, "EAF2F8")
        for idx, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if widths:
                cell.width = Inches(widths[idx])
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(8)


def add_caption(doc, text, created):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)
    for run in p.runs:
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(89, 89, 89)
    created.append(p._p)


def add_picture(doc, path, caption, created, width=6.25, alt_text=""):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    shape = run.add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("descr", alt_text or caption)
    p.paragraph_format.space_after = Pt(2)
    created.append(p._p)
    add_caption(doc, caption, created)


def add_metric_table(doc, headers, rows, widths, created):
    table = doc.add_table(rows=1, cols=len(headers))
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = header
    for values in rows:
        cells = table.add_row().cells
        for i, value in enumerate(values):
            cells[i].text = str(value)
    style_table(table, widths)
    created.append(table._tbl)
    return table


def main():
    doc = Document(SOURCE)
    paragraphs = doc.paragraphs

    replacements = {
        0: "CineSense",
        1: "Efficient Multimodal and Long-Tail-Aware Movie Genre Prediction",
        3: "Verified test micro-F1: 0.5705  |  macro-F1: 0.5108  |  mAP: 0.5331",
        5: "Final implementation and evidence audit: 24 August 2026",
        8: "This report records the completed redesign of CineSense, a multilabel movie-genre predictor that fuses poster imagery with plot text while explicitly addressing label imbalance, reproducibility, and deployment. The implemented system includes a permanent train/validation/test split, cleaned text inputs, frozen pretrained encoders, gated fusion, imbalance-aware losses, class-wise threshold tuning, structured evaluation, error analysis, and a Streamlit inference interface.",
        9: "The final selected model uses DistilBERT text features, EfficientNet-B0 visual features, learned gated fusion, and asymmetric loss. Model selection used validation results only; the held-out test set was evaluated once after selection. On 859 test examples, the final checkpoint achieved micro-F1 0.5705, macro-F1 0.5108, weighted-F1 0.5857, mAP 0.5331, LRAP 0.7599, precision@3 0.4719, and recall@3 0.7139.",
        10: "Ablations confirm that multimodal fusion materially outperforms either modality alone. Class-wise threshold tuning also raises validation micro-F1 from 0.5677 at the neutral 0.5 threshold to 0.5806. Error analysis shows the remaining weakness is concentrated in rare genres and examples without plot summaries, rather than a general failure across all labels.",
        11: "The earlier repository record of 0.6333 validation micro-F1 is retained as historical evidence but is not treated as directly comparable because it predates the permanent split protocol. The verified numbers in this final report are generated by the redesigned, leakage-audited pipeline.",
        30: "6. Experimental Results and Verified Evaluation",
        31: "Section 6.1 preserves historical experiments for traceability. Section 6.2 reports the controlled redesign experiments, and Section 6.3 reports the single held-out test evaluation used for the final claim.",
        33: "The best historical configuration reported micro-F1 0.6333 on an earlier validation setup. It remains useful as a development record, but it is not a held-out test result and is not directly comparable with the permanent split results below.",
        35: "Historical ablations indicated that image augmentation and backbone selection affected performance. The redesigned experiments below isolate modality, fusion, and loss choices on one permanent split.",
        44: "9. Remaining Limitations and Risks",
        45: "The core reproducibility gaps identified in the original audit are resolved. Remaining limitations are scientific rather than missing implementation.",
        46: "Rare-label uncertainty: genres such as TV Movie and Foreign have very small test support, so their class metrics have wide uncertainty.",
        47: "Missing text sensitivity: the 23 test examples without an overview have substantially weaker macro-F1 than examples with plot text.",
        48: "Single-split estimate: the test set is properly held out, but repeated grouped cross-validation would provide confidence intervals for model-comparison claims.",
        49: "Gate interpretation: learned modality weights describe model behavior but should not be presented as causal explanations.",
        50: "External pretrained weights and the Python environment must remain pinned or cached for fully offline reproduction.",
        51: "10. Recommended Next Work",
        52: "Use grouped cross-validation within the development data to estimate uncertainty without touching the locked test set.",
        53: "Prioritize rare-label sampling or calibration, explicit missing-modality training, and lightweight deployment optimization.",
        54: "11. Overall Assessment",
        55: "CineSense is now a reproducible end-to-end multimodal research prototype. It supports controlled training, permanent data partitions, multimodal ablation, long-tail-aware optimization, class-specific decision thresholds, held-out evaluation, qualitative and quantitative error analysis, checkpointed inference, and a tested Streamlit interface.",
        56: "The evidence supports the claim that learned text-image fusion improves genre prediction over either modality alone, while identifying rare classes and missing summaries as the main remaining failure modes. The historical 0.6333 validation score is preserved for traceability but is not substituted for the verified held-out result.",
    }
    for idx, text in replacements.items():
        if idx < len(paragraphs):
            replace_paragraph(paragraphs[idx], text)

    paragraphs[45].style = doc.styles["Normal"]
    for idx in range(46, 51):
        paragraphs[idx].style = doc.styles["List Bullet"]
    paragraphs[51].style = doc.styles["Heading 1"]
    paragraphs[52].style = doc.styles["List Bullet"]
    paragraphs[53].style = doc.styles["List Bullet"]
    paragraphs[54].style = doc.styles["Heading 1"]
    paragraphs[55].style = doc.styles["Normal"]
    paragraphs[56].style = doc.styles["Normal"]

    anchor = next((p for p in doc.paragraphs if p.text.strip().startswith("7. Saved Champion Models")), None)
    if anchor is None:
        anchor = next((p for p in doc.paragraphs if p.text.strip().startswith("Appendix A")), None)
    if anchor is None:
        anchor = doc.add_paragraph("Appendix A - Evidence Basis")

    created = []
    p = doc.add_paragraph("6.2 Controlled Redesign Ablations", style="Heading 2")
    created.append(p._p)
    p = doc.add_paragraph(
        "All variants use the same permanent 4,012/860/859 train/validation/test partition. "
        "The test partition remained untouched during model selection. The table separates the neutral 0.5 decision rule from class-wise thresholds learned only on validation predictions."
    )
    created.append(p._p)
    add_metric_table(
        doc,
        ["Variant", "Micro-F1 @ 0.5", "Tuned micro-F1", "Tuned macro-F1"],
        [
            ["Text-only + BCE", "0.4467", "0.5515", "0.4426"],
            ["Image-only + BCE", "0.4671", "0.5313", "0.4200"],
            ["Concatenation fusion + BCE", "0.5543", "0.5913", "0.5078"],
            ["Gated fusion + BCE", "0.5546", "0.5934", "0.4928"],
            ["Gated fusion + focal loss", "0.5500", "0.5869", "0.5021"],
            ["Gated fusion + asymmetric loss", "0.5677", "0.5806", "0.5110"],
        ],
        [2.55, 1.2, 1.2, 1.2],
        created,
    )
    p = doc.add_paragraph(
        "The asymmetric-loss model was selected because it produced the best validation macro-F1 and the best neutral-threshold micro-F1, matching the project's long-tail objective. Gated BCE achieved the highest tuned micro-F1, which is reported transparently rather than hidden by the selection decision."
    )
    created.append(p._p)

    p = doc.add_paragraph("6.3 Final Held-Out Test Result", style="Heading 2")
    created.append(p._p)
    add_metric_table(
        doc,
        ["Metric", "Result", "Interpretation"],
        [
            ["Micro-F1", "0.5705", "Overall multilabel balance"],
            ["Macro-F1", "0.5108", "Equal weight per genre"],
            ["Weighted-F1", "0.5857", "Support-weighted class result"],
            ["Mean average precision", "0.5331", "Ranking quality by class"],
            ["LRAP", "0.7599", "Per-example label ranking"],
            ["Precision@3", "0.4719", "Relevant labels among top three"],
            ["Recall@3", "0.7139", "True labels recovered in top three"],
            ["Hamming loss", "0.1028", "Fraction of incorrect label decisions"],
            ["Mean visual/text gate", "0.4551 / 0.5449", "Average learned modality allocation"],
        ],
        [1.75, 1.35, 3.05],
        created,
    )
    p = doc.add_paragraph(
        "The split audit found zero duplicate movie identifiers across partitions. The final evaluation artifacts include aggregate metrics, prediction arrays, thresholds, per-genre scores, frequency-band summaries, modality disagreement counts, and qualitative examples."
    )
    created.append(p._p)

    p = doc.add_paragraph("6.4 Error Analysis", style="Heading 2")
    created.append(p._p)
    p = doc.add_paragraph(
        "Performance rises with label frequency: mean per-class F1 is 0.4511 for low-frequency genres, 0.4856 for medium-frequency genres, and 0.6099 for high-frequency genres. Strong classes include Western (0.7907), Drama (0.7267), Animation (0.6842), Documentary (0.6379), and Horror (0.6364). The weakest include TV Movie (0.0926), Foreign (0.2373), Fantasy (0.3934), and Adventure (0.3969)."
    )
    created.append(p._p)
    p = doc.add_paragraph(
        "Plot availability is consequential. Test examples with an overview achieve micro-F1 0.5731 and macro-F1 0.5144, compared with 0.4179 and 0.1513 for the 23 examples without an overview. Tagline-present examples also outperform tagline-missing examples. On validation data, text-only beats image-only on 323 examples, image-only wins on 315, and fusion improves over both on 144, confirming complementary modalities while leaving room for stronger fusion regularization."
    )
    created.append(p._p)
    add_picture(
        doc,
        PLOTS / "test_per_genre_f1.png",
        "Figure 1. Held-out test F1 by genre, ordered from strongest to weakest.",
        created,
        alt_text="Horizontal bar chart of held-out test F1 for each movie genre.",
    )
    add_picture(
        doc,
        PLOTS / "test_frequency_bands.png",
        "Figure 2. Mean held-out per-class F1 increases with training-label frequency.",
        created,
        width=5.7,
        alt_text="Bar chart comparing mean F1 for low, medium, and high frequency genre bands.",
    )
    add_picture(
        doc,
        PLOTS / "test_gate_distribution.png",
        "Figure 3. Distribution of learned visual and text gate weights on the test set.",
        created,
        width=5.7,
        alt_text="Distribution plot of visual and text gating weights on held-out examples.",
    )

    for element in created:
        anchor._p.addprevious(element)

    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    doc.core_properties.title = "CineSense Final Project Report"
    doc.core_properties.subject = "Verified multimodal movie genre prediction implementation and results"
    doc.core_properties.keywords = "CineSense, multilabel classification, multimodal learning, gated fusion, long-tail learning"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
