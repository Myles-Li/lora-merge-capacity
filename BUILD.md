# Rebuild the preprint

The source loads the [official JMLR style](https://github.com/JmlrOrg/jmlr-style-file/blob/f413f638b407af76074813f8f88a82a7a5a81e9d/jmlr2e.sty) with its preprint option. This is an independent manuscript. The style does not imply submission, acceptance or endorsement.

Use the unmodified [jmlr2e.sty](https://raw.githubusercontent.com/JmlrOrg/jmlr-style-file/f413f638b407af76074813f8f88a82a7a5a81e9d/jmlr2e.sty) in the same directory as the main source. The style file is fetched separately and retains its upstream notices. Its SHA-256 is `a430a875d561235951800e4e21d2631e18ddf0b369646ec276f43ea5080f27c3`. Keep LF line endings. The MIT terms in [STYLE-LICENSE](STYLE-LICENSE) cover the adapted starter and paper utilities. See [README.md](README.md) for manuscript and code licenses.

## Current PDF

Install Tectonic on PATH and use Python 3.11 or newer. The tested engine is Tectonic 0.17.0. From the repository root, run

```sh
python -m pip install -r requirements-paper.txt
python -B build.py --fetch-style --output rebuilt.pdf
python -B check_pdf.py rebuilt.pdf
```

The build reads [note.tex](note.tex). The fetch option downloads the pinned style if missing and checks the digest before saving it. An existing file must match. You can also obtain the style from the link above and omit the fetch option. Tectonic may fetch missing TeX resources on first use. With the style present and the cache populated, run `python -B build.py --cached --output rebuilt.pdf` for an offline build. Omitting the output option replaces [note.pdf](note.pdf) on success. Intermediate files are built in a temporary directory.

The build defaults to `SOURCE_DATE_EPOCH=1797984000`. Different TeX resources, engine builds or environment overrides can change the bytes. Use the release checksums to verify downloaded files. Check each rendered page as well as the diagnostics. The PDF checker tests common layout and metadata problems. It cannot verify mathematics or all visible text.

## Archived layout

The original [note.typ](note.typ) corresponds to the [v1.1.0 PDF](https://github.com/Myles-Li/lora-merge-capacity/releases/download/v1.1.0/note.pdf). With the Typst Python binding pinned in [requirements.txt](requirements.txt), the earlier build command is

```sh
python -c "import typst; typst.compile('note.typ',output='earlier.pdf',ignore_system_fonts=True,timestamp=1797897600)"
```
