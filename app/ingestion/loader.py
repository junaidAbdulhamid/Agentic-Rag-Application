from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError


def load_pdf(file_content: bytes) -> list[dict]:

    try:

        reader = PdfReader(BytesIO(file_content))

        pages = []

        for page_number, page in enumerate(

            reader.pages,

            start=1

        ):

            text = page.extract_text() or ""

            # PostgreSQL text columns cannot store NUL bytes, which some
            # PDFs produce during extraction.
            text = text.replace("\x00", "")

            if text.strip():

                pages.append({

                    "page_number": page_number,

                    "content": text

                })

    except PyPdfError as error:

        # Malformed/corrupt PDF: a client error, not a server failure.
        raise ValueError("Unreadable PDF file.") from error

    return pages
