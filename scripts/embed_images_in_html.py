import base64
import mimetypes
import os
import re
from pathlib import Path


def embed_images(html_path: Path, output_path: Path) -> int:
    html = html_path.read_text(encoding="utf-8")

    # Find all <img ... src="..."> occurrences
    pattern = re.compile(r"<img([^>]*?)src=\"([^\"]+)\"([^>]*)>")

    def repl(match):
        pre_attrs = match.group(1)
        src = match.group(2)
        post_attrs = match.group(3)

        # Only embed local files (skip data: and http/https)
        if src.startswith("data:") or src.startswith("http://") or src.startswith("https://"):
            return match.group(0)

        # Resolve image path relative to HTML file
        img_path = (html_path.parent / src).resolve()
        if not img_path.exists():
            # Try relative to project root
            proj_img_path = (Path.cwd() / src).resolve()
            if proj_img_path.exists():
                img_path = proj_img_path
            else:
                # Leave as-is if file missing
                return match.group(0)

        mime, _ = mimetypes.guess_type(str(img_path))
        if mime is None:
            # Default to png if unknown
            mime = "image/png"

        data = img_path.read_bytes()
        b64 = base64.b64encode(data).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"

        return f"<img{pre_attrs}src=\"{data_uri}\"{post_attrs}>"

    embedded_html = pattern.sub(repl, html)
    output_path.write_text(embedded_html, encoding="utf-8")
    return embedded_html.count("data:image")


if __name__ == "__main__":
    root = Path.cwd()
    html_in = root / "PDI_Master_Final_Report.html"
    html_out = root / "PDI_Master_Final_Report_embedded.html"
    if not html_in.exists():
        raise SystemExit(f"HTML not found: {html_in}")
    count = embed_images(html_in, html_out)
    print(f"Embedded {count} images into {html_out.name}")


