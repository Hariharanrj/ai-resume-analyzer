import PyPDF2
import docx
import io


def extract_text(uploaded_file) -> str:
    """Extract raw text from uploaded PDF or DOCX file."""
    filename = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()

    if filename.endswith(".pdf"):
        return _extract_pdf(raw_bytes)
    elif filename.endswith(".docx"):
        return _extract_docx(raw_bytes)
    else:
        raise ValueError(f"Unsupported file type: {filename}")


def _extract_pdf(raw_bytes: bytes) -> str:
    reader = PyPDF2.PdfReader(io.BytesIO(raw_bytes))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n\n".join(pages)


def _extract_docx(raw_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(raw_bytes))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)
