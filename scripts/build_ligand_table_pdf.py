"""Render hydra_workflow/data/ligand_protonation_table_v1.json as a readable PDF for the UI.

Run with the workflow's dependencies installed:
    python scripts/build_ligand_table_pdf.py [OUTPUT_PDF]
The web app serves it as ui/public/docs/hydra-ligand-table.pdf (proptimus-hydra repo);
default OUTPUT_PDF: hydra-ligand-table.pdf in the current directory.
Ligand names, atom names and bonds come from the CCD bundled with biotite (offline).
"""

import io
import json
import sys
import textwrap
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import biotite.interface.rdkit as biotite_rdkit
import biotite.structure.info as ccd
import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = REPO_ROOT / "hydra_workflow" / "data" / "ligand_protonation_table_v1.json"
OUTPUT_PATH = Path(sys.argv[1] if len(sys.argv) > 1 else "hydra-ligand-table.pdf")

ACCENT = "#0891b2"
TEXT = "#1e293b"
MUTED = "#64748b"
ROWS_PER_PAGE = 6
ROWS_ON_FIRST_PAGE = 3

INTRO = (
    "HYDRA assigns formal charges to ligands before adding hydrogens. For the ligands listed\n"
    "below, the charges are taken from this curated table, based on experimental data, instead\n"
    "of being predicted. Each entry applies within the stated pH range."
)
HOW_TO_READ = (
    "How to read this table\n"
    "•  Ligand: three-letter code from the Chemical Component Dictionary (CCD) and its name.\n"
    "•  Structure: charged atoms are highlighted and labelled with their atom name.\n"
    "•  Charged atoms: atom names as in the PDB file, with their formal charge.\n"
    "•  Net charge: total charge of the ligand in the given pH range.\n"
    "•  Source: clickable link to the reference of the entry, where available."
)


def structure_image(code: str, charges: dict[str, int]):
    """2D drawing of the ligand with the curated charges, charged atoms highlighted."""

    atoms = ccd.residue(code)
    atoms = atoms[atoms.element != "H"]
    mol = Chem.RWMol(biotite_rdkit.to_mol(atoms, explicit_hydrogen=False))
    highlighted = []
    for atom, name in zip(mol.GetAtoms(), atoms.atom_name):
        atom.SetFormalCharge(charges.get(name, 0))
        if name in charges:
            atom.SetProp("atomNote", name)
            highlighted.append(atom.GetIdx())
    mol.UpdatePropertyCache(strict=False)
    Chem.rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DCairo(500, 360)
    options = drawer.drawOptions()
    options.setHighlightColour((0.03, 0.57, 0.70, 0.35))
    options.clearBackground = False
    options.fixedBondLength = 80
    options.minFontSize = 20
    options.annotationFontScale = 0.8
    drawer.DrawMolecule(mol, highlightAtoms=highlighted, highlightBonds=[])
    drawer.FinishDrawing()
    return mpimg.imread(io.BytesIO(drawer.GetDrawingText()), format="png")


def format_pH(value: float) -> str:
    """pH with up to two decimals, at least one (7.0, 6.95, 3.13)."""

    text = f"{float(value):.2f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def source_link(source) -> tuple[str, str] | None:
    """(short label, URL) of an entry's source; a DOI links to doi.org. None without a source."""

    if not isinstance(source, str) or not source.strip():
        return None
    source = source.strip()
    if source.startswith(("http://", "https://")):
        return urlparse(source).netloc.removeprefix("www."), source
    doi = source.removeprefix("doi:")
    return f"doi:{doi}", f"https://doi.org/{doi}"


def table_rows() -> list[dict]:
    table = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    rows = []
    for code in sorted(table):
        for entry in sorted(table[code], key=lambda e: e["pH_range"][0]):
            charges = entry["formal_charges_map"]
            low, high = entry["pH_range"]
            rows.append(
                {
                    "code": code,
                    "name": ccd.full_name(code).capitalize(),
                    "ph": f"pH {format_pH(low)} – {format_pH(high)}",
                    "charged": "\n".join(f"{atom}  ({q:+d})" for atom, q in charges.items()) or "none",
                    "net": f"{sum(charges.values()):+d}" if charges else "0",
                    "image": structure_image(code, charges),
                    "source": source_link(entry.get("source")),
                }
            )
    return rows


def new_page(page_number: int):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.text(0.5, 0.025, f"HYDRA · curated ligand protonation states · page {page_number}",
             ha="center", fontsize=8, color=MUTED)
    return fig


def draw_header(fig):
    fig.text(0.08, 0.94, "HYDRA", fontsize=12, color=ACCENT, weight="bold")
    fig.text(0.08, 0.905, "Curated ligand protonation states", fontsize=20, color=TEXT, weight="bold")
    fig.text(0.08, 0.88, f"Generated {date.today():%d %B %Y}", fontsize=9, color=MUTED)
    fig.text(0.08, 0.80, INTRO, fontsize=10.5, color=TEXT, linespacing=1.6, va="bottom")
    fig.text(0.08, 0.66, HOW_TO_READ, fontsize=9.5, color=TEXT, linespacing=1.7, va="bottom")


def draw_column_titles(fig, top: float):
    for x, title in ((0.08, "Ligand"), (0.33, "Structure"), (0.62, "pH range"), (0.76, "Charged atoms"), (0.92, "Net")):
        fig.text(x, top, title, fontsize=9, color=ACCENT, weight="bold")
    fig.add_artist(plt.Line2D([0.08, 0.95], [top - 0.01, top - 0.01], color=ACCENT, linewidth=1.2))


def draw_row(fig, row: dict, top: float, height: float):
    middle = top - height / 2
    fig.text(0.08, middle + 0.012, row["code"], fontsize=14, color=TEXT, weight="bold", va="center")
    # wrapped to the ligand column, so long names do not run into the structure image
    name = textwrap.fill(row["name"], width=26)
    fig.text(0.08, middle - 0.006, name, fontsize=9, color=MUTED, va="top")
    if row["source"]:
        label, url = row["source"]
        name_bottom = middle - 0.006 - 0.0135 * (name.count("\n") + 1)
        # url= makes the text a clickable link in the PDF
        fig.text(0.08, name_bottom - 0.01, f"Source: {label}", fontsize=7, color=ACCENT, va="top", url=url)
    ax = fig.add_axes((0.30, top - height + 0.01, 0.28, height - 0.02))
    ax.imshow(row["image"])
    ax.axis("off")
    fig.text(0.62, middle, row["ph"], fontsize=10, color=TEXT, va="center")
    fig.text(0.76, middle, row["charged"], fontsize=10, color=TEXT, va="center", linespacing=1.5)
    fig.text(0.92, middle, row["net"], fontsize=12, color=TEXT, weight="bold", va="center")
    fig.add_artist(plt.Line2D([0.08, 0.95], [top - height, top - height], color="#e2e8f0", linewidth=0.8))


def main():
    rows = table_rows()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    row_height = 0.135
    with PdfPages(OUTPUT_PATH, metadata={"Title": "HYDRA – Curated ligand protonation states"}) as pdf:
        page, start = 1, 0
        while start < len(rows):
            fig = new_page(page)
            if page == 1:
                draw_header(fig)
                top, capacity = 0.60, ROWS_ON_FIRST_PAGE
            else:
                top, capacity = 0.94, ROWS_PER_PAGE
            draw_column_titles(fig, top)
            for i, row in enumerate(rows[start:start + capacity]):
                draw_row(fig, row, top - 0.02 - i * row_height, row_height)
            pdf.savefig(fig)
            plt.close(fig)
            page, start = page + 1, start + capacity
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
