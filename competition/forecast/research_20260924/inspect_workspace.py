"""Read the original workspace files; preserve a manifest and document extracts."""
from pathlib import Path
import hashlib
import json
import struct
from html.parser import HTMLParser

import numpy as np
import pandas as pd
from pypdf import PdfReader
from docx import Document

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)

    def handle_data(self, text):
        if not self.skip and text.strip():
            self.parts.append(text.strip())


def main():
    extracts = OUT / "document_extracts"
    extracts.mkdir(exist_ok=True)
    rows = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or OUT in path.parents:
            continue
        raw = path.read_bytes()
        rel = path.relative_to(ROOT).as_posix()
        row = {"path": rel, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        ext = path.suffix.lower()
        body = None
        try:
            if ext == ".pdf":
                pdf = PdfReader(path)
                pages = [page.extract_text() or "" for page in pdf.pages]
                body = "\n\n".join(f"[PAGE {i + 1}]\n{text}" for i, text in enumerate(pages))
                row.update(pages=len(pages), empty_pages=sum(not p.strip() for p in pages))
            elif ext == ".docx":
                doc = Document(path)
                body = "\n".join([p.text for p in doc.paragraphs] + [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows])
            elif ext == ".html":
                parser = VisibleText()
                parser.feed(raw.decode("utf-8-sig"))
                body = "\n".join(parser.parts)
            elif ext == ".ipynb":
                notebook = json.loads(raw)
                body = "\n\n".join(f"[{cell['cell_type']}]\n{''.join(cell.get('source', []))}" for cell in notebook["cells"])
                row["cells"] = len(notebook["cells"])
            elif ext == ".json":
                obj = json.loads(raw)
                row["keys"] = list(obj) if isinstance(obj, dict) else f"list[{len(obj)}]"
            elif ext in (".py", ".sh", ".md"):
                body = raw.decode("utf-8-sig")
            elif ext == ".csv":
                frame = pd.read_csv(path)
                num = frame.select_dtypes(include="number")
                row.update(shape=list(frame.shape), columns=list(frame.columns), nulls=int(frame.isna().sum().sum()), numeric_min=float(num.min().min()) if num.size else None, numeric_max=float(num.max().max()) if num.size else None)
            elif ext in (".npz", ".npy"):
                data = np.load(path, allow_pickle=False)
                arrays = {"array": data} if ext == ".npy" else {key: data[key] for key in data.files}
                row["arrays"] = {key: {"shape": list(arr.shape), "dtype": str(arr.dtype), "finite": bool(np.isfinite(arr).all()), "min": float(np.nanmin(arr)), "max": float(np.nanmax(arr))} for key, arr in arrays.items()}
                if ext == ".npz":
                    data.close()
            elif ext == ".safetensors":
                header_size = struct.unpack("<Q", raw[:8])[0]
                header = json.loads(raw[8:8 + header_size])
                ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
                expected = 8 + header_size + max(ends)
                row.update(header_bytes=header_size, tensor_count=len(ends), expected_bytes=expected, complete=len(raw) == expected)
            else:
                row["status"] = "binary metadata only"
            if body is not None:
                dest = extracts / (rel.replace("/", "__") + ".txt")
                dest.write_text(body, encoding="utf-8")
                row["text_characters"] = len(body)
                row["extract"] = dest.relative_to(OUT).as_posix()
        except Exception as exc:
            row["read_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    (OUT / "workspace_manifest.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    for row in rows:
        if any(k in row for k in ("pages", "read_error", "complete")):
            print(json.dumps({k: v for k, v in row.items() if k not in ("sha256", "extract")}, ensure_ascii=False))
    print(f"Inspected {len(rows)} files; saved document extracts and manifest.")


if __name__ == "__main__":
    main()
