import base64
import io

from PIL import Image, ImageOps
from pypdf import PdfReader

MAX_PDF_PAGES = 25  # keeps free-tier token use under control


def extract_pdf_text(data: bytes):
    """Return (text, pages_read, pages_total). Raises ValueError for locked PDFs."""
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("this PDF is password protected")

    total = len(reader.pages)
    parts = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts).strip(), min(total, MAX_PDF_PAGES), total


def chunk_text(text: str, size: int = 8000):
    return [text[i:i + size] for i in range(0, len(text), size)]


def _open_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)  # fixes sideways phone photos
    return img.convert("RGB")           # handles PNG transparency and WebP


def image_to_data_url(data: bytes, max_side: int = 1280) -> str:
    """Shrink the image and encode it so it can be sent inside an API request."""
    img = _open_image(data)
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def make_thumbnail(data: bytes, side: int = 240) -> bytes:
    img = _open_image(data)
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()
