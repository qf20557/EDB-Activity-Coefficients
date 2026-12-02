"""Read solution presets from 'Activity Coefficient Solutions.xlsx' using only the Python standard library."""
import re
import xml.etree.ElementTree as ET
import zipfile

from .config import PRESETS_PATH

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_CELL_REF = re.compile(r"^([A-Z]+)(\d+)$")


def _col_index(letters):
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _fmt_num(raw):
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    try:
        val = float(text)
    except ValueError:
        return text
    # Eliminate binary float formatting artifacts stored in Excel XML (e.g. 0.92669999999999997 -> 0.9267)
    return f"{round(val, 10):.10g}"


def _read_xlsx_rows(path):
    with zipfile.ZipFile(path) as zf:
        sst = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{_NS}si"):
                sst.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))

        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in zf.namelist():
            sheets = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            if not sheets:
                return []
            sheet_name = sheets[0]

        sroot = ET.fromstring(zf.read(sheet_name))
        rows = []
        for row_el in sroot.findall(f".//{_NS}row"):
            cells = {}
            for c in row_el.findall(f"{_NS}c"):
                ref = c.attrib.get("r", "")
                m = _CELL_REF.match(ref)
                col = _col_index(m.group(1)) if m else len(cells)
                ctype = c.attrib.get("t")
                if ctype == "inlineStr":
                    val = "".join(t.text or "" for t in c.iter(f"{_NS}t"))
                else:
                    v_el = c.find(f"{_NS}v")
                    if v_el is None or v_el.text is None:
                        val = None
                    elif ctype == "s":
                        val = sst[int(v_el.text)]
                    else:
                        val = v_el.text
                cells[col] = val
            if cells and any(v is not None and str(v).strip() != "" for v in cells.values()):
                width = max(cells) + 1
                rows.append([cells.get(i) for i in range(width)])
        return rows


def _norm_header(text):
    return re.sub(r"[^a-z0-9]+", "", str(text or "").strip().lower())


def load_solution_presets(path=PRESETS_PATH):
    """Return a list of preset dicts loaded from Activity Coefficient Solutions.xlsx."""
    if not path.exists():
        return []
    rows = _read_xlsx_rows(path)
    if len(rows) < 2:
        return []

    headers = {_norm_header(h): i for i, h in enumerate(rows[0])}

    def col(candidates):
        for key in candidates:
            if key in headers:
                return headers[key]
        return None

    c_mf = col(("molefraction", "x", "xa", "mfs"))
    c_vol = col(("volatile", "componenta", "compa", "a"))
    c_vol_m = col(("volatilemassg", "volatilemass", "massa", "massag"))
    c_inv = col(("involatile", "componentb", "compb", "b"))
    c_inv_m = col(("involatilemassg", "involatilemass", "massb", "massbg"))
    c_sol = col(("solvent", "temporarysolvent"))
    c_sol_m = col(("solventmassg", "solventmass", "masss", "masssolvent"))

    if None in (c_vol, c_vol_m, c_inv, c_inv_m, c_sol, c_sol_m):
        raise ValueError(
            f"{path.name} is missing required columns "
            "(Volatile, Volatile Mass (g), Involatile, Involatile Mass (g), Solvent, Solvent Mass (g))."
        )

    def cell(row, idx):
        return row[idx] if idx is not None and idx < len(row) else None

    presets = []
    for row in rows[1:]:
        volatile = str(cell(row, c_vol) or "").strip()
        involatile = str(cell(row, c_inv) or "").strip()
        solvent = str(cell(row, c_sol) or "").strip()
        if not (volatile and involatile and solvent):
            continue
        mf = _fmt_num(cell(row, c_mf))
        mass_a = _fmt_num(cell(row, c_vol_m))
        mass_b = _fmt_num(cell(row, c_inv_m))
        mass_s = _fmt_num(cell(row, c_sol_m))
        prefix = f"x={mf} · " if mf else ""
        label = f"{prefix}{volatile} / {involatile} in {solvent} ({mass_a} g / {mass_b} g / {mass_s} g)"
        presets.append(
            dict(
                label=label,
                mole_fraction=mf,
                volatile=volatile,
                mass_a=mass_a,
                involatile=involatile,
                mass_b=mass_b,
                solvent=solvent,
                mass_s=mass_s,
            )
        )
    return presets
