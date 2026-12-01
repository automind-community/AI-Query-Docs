"""
scripts/create_sample_pdfs.py
==============================
Creates sample PDF files in the samples/ folder for testing the extraction module.

Generates:
  - sample_simple.pdf       – 3 pages, clean text
  - sample_multipage.pdf    – 6 pages, varied content
  - sample_table.pdf        – table-like layout (difficult case)
  - sample_two_column.pdf   – two-column layout (difficult case)
  - sample_empty_page.pdf   – has one blank page (edge case)

Run from project root:
    python scripts/create_sample_pdfs.py
"""

from pathlib import Path
import fitz  # PyMuPDF

SAMPLES_DIR = Path(__file__).parent.parent / "samples"

FONT = "helv"
FONTSIZE = 11
LINE_HEIGHT = 16


def _add_text_page(doc: fitz.Document, title: str, body: str) -> None:
    """
    Append one A4 page to *doc* with a title line followed by body text.

    Text is placed line-by-line using a simple y-cursor.  Lines beyond y=800
    are silently dropped because this helper is not a full layout engine – it
    is only intended for short sample content.  If a body string would exceed
    the page, split it into a shorter string before calling this function.
    """
    page = doc.new_page(width=595, height=842)  # A4 points
    y = 60
    page.insert_text((50, y), title, fontname=FONT, fontsize=14, color=(0, 0, 0))
    y += 30
    for line in body.splitlines():
        if y > 800:
            # Content truncated: page is full.  Keep this comment so the
            # behaviour is explicit rather than a silent data loss surprise.
            break
        page.insert_text((50, y), line, fontname=FONT, fontsize=FONTSIZE, color=(0, 0, 0))
        y += LINE_HEIGHT


def _create_simple_pdf(samples_dir: Path) -> None:
    doc = fitz.open()

    _add_text_page(doc, "AI QueryDocs – Simple Sample (Page 1)",
        "This is page one of the simple sample PDF.\n"
        "It contains straightforward, clean text that the extraction module\n"
        "should process without any issues.\n\n"
        "Machine learning is a subset of artificial intelligence.\n"
        "It enables systems to learn automatically from data.\n"
        "Common algorithms include linear regression, decision trees,\n"
        "random forests, support vector machines, and neural networks."
    )

    _add_text_page(doc, "AI QueryDocs – Simple Sample (Page 2)",
        "This is page two of the simple sample PDF.\n\n"
        "Natural Language Processing (NLP) allows computers to understand\n"
        "and generate human language. Applications include:\n"
        "- Text classification\n"
        "- Named entity recognition\n"
        "- Machine translation\n"
        "- Question answering systems\n\n"
        "Large language models (LLMs) have significantly advanced NLP in\n"
        "recent years."
    )

    _add_text_page(doc, "AI QueryDocs – Simple Sample (Page 3)",
        "This is page three of the simple sample PDF.\n\n"
        "Retrieval-Augmented Generation (RAG) combines the strengths of\n"
        "retrieval systems and generative models. The pipeline typically:\n"
        "1. Accepts a user question.\n"
        "2. Retrieves relevant document chunks from a vector store.\n"
        "3. Passes the question and retrieved context to an LLM.\n"
        "4. Returns a cited, grounded answer to the user.\n\n"
        "This project (AI QueryDocs) implements a RAG pipeline over\n"
        "uploaded PDF and TXT documents."
    )

    out = samples_dir / "sample_simple.pdf"
    doc.save(str(out))
    doc.close()
    print("Created: sample_simple.pdf")


def _create_multipage_pdf(samples_dir: Path) -> None:
    doc = fitz.open()

    pages_content = [
        ("Data Science Overview – Page 1",
         "Data science is an interdisciplinary field that uses scientific methods,\n"
         "processes, algorithms and systems to extract knowledge and insights from\n"
         "structured and unstructured data.\n\n"
         "It applies knowledge from many areas including statistics, computer\n"
         "science, information science, and domain expertise."),

        ("Data Collection – Page 2",
         "Data collection is the first step in any data science project.\n"
         "Sources include databases, APIs, web scraping, surveys, and sensors.\n\n"
         "Data quality is paramount. Common issues:\n"
         "- Missing values\n"
         "- Duplicate records\n"
         "- Inconsistent formatting\n"
         "- Outliers and noise"),

        ("Data Cleaning – Page 3",
         "Data cleaning (or data wrangling) transforms raw data into a usable form.\n\n"
         "Steps typically include:\n"
         "1. Handling missing values (imputation or removal)\n"
         "2. Removing duplicates\n"
         "3. Standardising formats (dates, categories)\n"
         "4. Detecting and treating outliers\n\n"
         "Python libraries: pandas, NumPy, scikit-learn."),

        ("Exploratory Data Analysis – Page 4",
         "Exploratory Data Analysis (EDA) summarises the main characteristics of data.\n\n"
         "Common EDA techniques:\n"
         "- Descriptive statistics (mean, median, std)\n"
         "- Histograms and box plots\n"
         "- Correlation matrices\n"
         "- Scatter plots\n\n"
         "Python libraries: matplotlib, seaborn, plotly."),

        ("Model Building – Page 5",
         "Model building involves selecting and training algorithms on cleaned data.\n\n"
         "The workflow:\n"
         "1. Split data into train/validation/test sets.\n"
         "2. Select candidate algorithms.\n"
         "3. Train models and tune hyperparameters.\n"
         "4. Evaluate using appropriate metrics.\n\n"
         "Metrics: accuracy, precision, recall, F1, RMSE, AUC-ROC."),

        ("Deployment and Monitoring – Page 6",
         "Deploying a model means making it available for real-world use.\n\n"
         "Options include REST APIs (Flask, FastAPI), batch processing pipelines,\n"
         "and cloud ML platforms (AWS SageMaker, GCP Vertex AI, Azure ML).\n\n"
         "Models must be monitored for data drift and performance degradation.\n"
         "Retraining pipelines should be automated where possible."),
    ]

    for title, body in pages_content:
        _add_text_page(doc, title, body)

    out = samples_dir / "sample_multipage.pdf"
    doc.save(str(out))
    doc.close()
    print("Created: sample_multipage.pdf")


def _create_table_pdf(samples_dir: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text((50, 50), "Algorithm Comparison Table",
                     fontname=FONT, fontsize=14, color=(0, 0, 0))

    headers = ["Algorithm", "Type", "Strength", "Weakness"]
    rows = [
        ["Linear Regression",    "Supervised",   "Interpretable",           "Linear only"],
        ["Decision Tree",        "Supervised",   "Handles non-linear",      "Overfits easily"],
        ["Random Forest",        "Supervised",   "Robust, accurate",        "Slow to train"],
        ["K-Means",              "Unsupervised", "Simple, fast",            "Fixed K required"],
        ["Neural Network",       "Supervised",   "Very powerful",           "Data hungry"],
        ["SVM",                  "Supervised",   "High dimensions",         "Slow on large data"],
        ["PCA",                  "Unsupervised", "Dimensionality reduction", "Loses variance"],
    ]

    col_x = [50, 170, 310, 430]
    y = 90

    # Header row
    for i, h in enumerate(headers):
        page.insert_text((col_x[i], y), h,
                         fontname=FONT, fontsize=11, color=(0, 0, 0.8))
    y += LINE_HEIGHT + 4
    page.draw_line((50, y - 2), (540, y - 2), color=(0, 0, 0), width=0.5)

    # Data rows
    for row in rows:
        for i, cell in enumerate(row):
            page.insert_text((col_x[i], y), cell,
                             fontname=FONT, fontsize=10, color=(0, 0, 0))
        y += LINE_HEIGHT
        page.draw_line((50, y - 2), (540, y - 2), color=(0.8, 0.8, 0.8), width=0.3)

    y += 20
    page.insert_text((50, y),
        "Note: 'Type' refers to the primary learning paradigm.",
        fontname=FONT, fontsize=10, color=(0.3, 0.3, 0.3))

    out = samples_dir / "sample_table.pdf"
    doc.save(str(out))
    doc.close()
    print("Created: sample_table.pdf")


def _create_two_column_pdf(samples_dir: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text((50, 40), "Two-Column Layout Sample",
                     fontname=FONT, fontsize=14, color=(0, 0, 0))

    col1_x = 50
    col2_x = 310

    left_lines = (
        "LEFT COLUMN\n\n"
        "Python is a high-level programming\n"
        "language known for its simplicity\n"
        "and readability.\n\n"
        "It was created by Guido van Rossum\n"
        "and released in 1991.\n\n"
        "Python is widely used in:\n"
        "- Web development\n"
        "- Data science\n"
        "- Machine learning\n"
        "- Automation\n"
        "- Scientific computing\n\n"
        "Its package ecosystem (PyPI) contains\n"
        "over 400,000 packages as of 2024."
    )

    right_lines = (
        "RIGHT COLUMN\n\n"
        "PyMuPDF (fitz) is a Python binding\n"
        "for the MuPDF library.\n\n"
        "It supports reading and writing:\n"
        "- PDF files\n"
        "- XPS files\n"
        "- EPUB documents\n\n"
        "Key features:\n"
        "- Fast text extraction\n"
        "- Page rendering to images\n"
        "- Annotation support\n"
        "- Form filling\n\n"
        "Install: pip install PyMuPDF\n"
        "Import: import fitz"
    )

    y = 70
    for line in left_lines.splitlines():
        page.insert_text((col1_x, y), line, fontname=FONT, fontsize=10, color=(0, 0, 0))
        y += LINE_HEIGHT

    y = 70
    for line in right_lines.splitlines():
        page.insert_text((col2_x, y), line, fontname=FONT, fontsize=10, color=(0, 0, 0))
        y += LINE_HEIGHT

    # Vertical divider between columns
    page.draw_line((295, 60), (295, 500), color=(0.7, 0.7, 0.7), width=0.5)

    out = samples_dir / "sample_two_column.pdf"
    doc.save(str(out))
    doc.close()
    print("Created: sample_two_column.pdf")


def _create_empty_page_pdf(samples_dir: Path) -> None:
    doc = fitz.open()

    _add_text_page(doc, "Document With Empty Page – Page 1",
        "This document tests edge-case handling.\n\n"
        "The next page is intentionally blank.\n"
        "The extraction module should not crash on empty pages.\n"
        "It should include the page in the output with an empty text string."
    )

    # Page 2: intentionally blank (no text inserted)
    doc.new_page(width=595, height=842)

    _add_text_page(doc, "Document With Empty Page – Page 3",
        "This is page 3 (after the blank page 2).\n\n"
        "The extraction module should correctly label this as page 3.\n"
        "Page numbering must follow the physical page order in the PDF."
    )

    out = samples_dir / "sample_empty_page.pdf"
    doc.save(str(out))
    doc.close()
    print("Created: sample_empty_page.pdf")


def main() -> None:
    """Generate all sample PDFs into the samples/ directory."""
    SAMPLES_DIR.mkdir(exist_ok=True)

    _create_simple_pdf(SAMPLES_DIR)
    _create_multipage_pdf(SAMPLES_DIR)
    _create_table_pdf(SAMPLES_DIR)
    _create_two_column_pdf(SAMPLES_DIR)
    _create_empty_page_pdf(SAMPLES_DIR)

    print("\nAll sample PDFs created in:", SAMPLES_DIR)


if __name__ == "__main__":
    main()
