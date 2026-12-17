"""The algebras of Section 11 in a notebook: a report page, a panel with menus and
buttons, a comparison table and the catalogue of the 26 families.

    import explore_panel as xp
    xp.show("G", "p=z4, h=p^-1, f=1")     # the report of one point, as a page
    xp.open_panel()                         # menus, fields, Compute, comparison, CSV
    xp.catalog()                            # the 26 families at a glance

The computations are those of explore.py (see its docstring); this module only
renders them.  The panel needs ipywidgets (present in Colab).
"""

from __future__ import annotations

import csv
import html
import re
from pathlib import Path

import sympy as sp

import explore as ex
from zz14641 import paper_data as PD
from zz14641.families import FAMILIES

SUPMAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
TOSUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")

# How the parameters of the explorer (the points of check 08) are tied to those of
# Table 8, family by family.
MEANING = {
    "B": "",
    "C": "h = λ(2p+1)/3, with lam = λ",
    "D": "h is a root of unity, or one of 1, p, p^-1, -p^-1",
    "G": "h as in D; f ≠ 0 is any scalar",
    "E": "s = 2h²",
    "J": "s = 2h²",
    "F": "sigma = σ = 2ph²",
    "I": "sigma = σ = (2qh²)^-1",
    "K": "",
    "L": "also the special members q=f=1, f=1,q=-1, f=-1,q=1, f=-1,q=-1, with h",
    "M": "h = (ρ1+ρ2)/2, f = ((ρ1−ρ2)/(ρ1+ρ2))², with rho1 = ρ1, rho2 = ρ2",
    "O": "h = (ρ1+ρ2)/2, f = ((ρ1−ρ2)/(ρ1+ρ2))², with rho1 = ρ1, rho2 = ρ2",
    "P": "h = (ρ1+ρ2)/2, f = ((ρ1−ρ2)/(ρ1+ρ2))², with rho1 = ρ1, rho2 = ρ2",
    "N": "f = (α+β)/2, g = (β−α)/2, with alpha = α, beta = β; also the special "
         "members g=0 (with f) and f=0 (with g)",
    "Q": "",
    "R": "",
    "V": "",
    "S": "eps = ε = 2h",
    "T": "zeta = ζ = 4h²",
    "U": "zeta = ζ = 4h²",
    "W": "h = (σ1+σ2)/2, f = −((σ1−σ2)/(σ1+σ2))², with sig1 = σ1, sig2 = σ2",
    "Z": "h = (σ1+σ2)/2, f = −((σ1−σ2)/(σ1+σ2))², with sig1 = σ1, sig2 = σ2",
}

VALUES_HELP = ("Values: <code>zN</code> is a primitive N-th root of unity (N dividing 20160), "
               "<code>zN^k</code> its k-th power, <code>i</code> = <code>z4</code>; fractions "
               "such as <code>-1/3</code> and multiples such as <code>2*z8^3</code> are allowed. "
               "At the PI points of Section 11 these parameters are roots of unity; orders up "
               "to 12 are accepted.")

STYLE = """<style>
.ozr {line-height: 1.45}
.ozr table {border-collapse: collapse; margin: 4px 0 12px}
.ozr th, .ozr td {border-bottom: 1px solid rgba(128,128,128,.35); padding: 3px 10px;
                  text-align: left; vertical-align: top}
.ozr th {font-weight: 600}
.ozr h3 {margin: 4px 0 8px} .ozr h4 {margin: 16px 0 4px}
.ozr .ok {color: #1a7f37; font-weight: 600} .ozr .bad {color: #cf222e; font-weight: 600}
.ozr table.grid td, .ozr table.grid th {padding: 1px 5px; text-align: center; min-width: 16px;
                  font-size: 90%; border-bottom: none}
.ozr .muted {opacity: .75; font-size: 92%}
</style>"""


# ------------------------------------------------------------------ text to HTML

def to_html(s):
    """Plain output of explore.py (x1y2³, ζ8^3, μ6, p^-1) as HTML with sub- and superscripts."""
    s = html.escape(str(s), quote=False)
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "<sup>" + m.group(0).translate(SUPMAP) + "</sup>", s)
    s = re.sub(r"ζ(\d+)\^(-?\d+)", r"ζ<sub>\1</sub><sup>\2</sup>", s)
    s = re.sub(r"([ζμ])_?(\d+)", r"\1<sub>\2</sub>", s)
    s = re.sub(r"(?<![A-Za-z])([xy])([12])", r"\1<sub>\2</sub>", s)
    s = re.sub(r"([ρσ])([12])", r"\1<sub>\2</sub>", s)
    s = re.sub(r"\^\(?(-?\d+)\)?", r"<sup>\1</sup>", s)
    s = re.sub(r"ζ_([A-Za-z])", r"ζ<sub>\1</sub>", s)
    s = re.sub(r"\^([a-z])(?![A-Za-z])", r"<sup>\1</sup>", s)
    s = re.sub(r"(?<![A-Za-z])-|-(?![A-Za-z])", "−", s)
    for a, b in (("ℤ^r", "ℤ<sup>r</sup>"), ("Λ_Z", "Λ<sub>Z</sub>"), ("ζN", "ζ<sub>N</sub>"),
                 ("ν_B", "ν<sub>B</sub>")):
        s = s.replace(a, b)
    return s


def _words(s):
    """The labels of check 08 ('[Z^4:Lambda]=16, ord kappa=8', 'Oz cap T3') in symbols."""
    for a, b in (("Lambda", "Λ"), ("kappa", "κ"), (" cap ", " ∩ "), ("[Z^", "[ℤ^")):
        s = s.replace(a, b)
    return s


def pretty(expr):
    """A SymPy expression with superscripts: (h*p)**2 - 1 -> (hp)² − 1."""
    s = sp.sstr(expr)
    s = re.sub(r"\*\*\((-?\d+)\)", lambda m: m.group(1).translate(TOSUP), s)
    s = re.sub(r"\*\*(\d+)", lambda m: m.group(1).translate(TOSUP), s)
    return s.replace("*", "")


def _cell(v, ok=None):
    text = to_html(v)
    if ok is True:
        return f"{text} <span class='ok'>✓</span>"
    if ok is False:
        return f"{text} <span class='bad'>✗</span>"
    return text


def _rows(rows):
    """rows: (label, value) or (label, value, ok)."""
    out = ["<table>"]
    for r in rows:
        out.append(f"<tr><th>{to_html(r[0])}</th><td>{_cell(r[1], r[2] if len(r) > 2 else None)}</td></tr>")
    out.append("</table>")
    return "".join(out)


def _table(head, body):
    out = ["<table><tr>" + "".join(f"<th>{to_html(h)}</th>" for h in head) + "</tr>"]
    for row in body:
        out.append("<tr>" + "".join(f"<td>{to_html(c)}</td>" for c in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def _grid(dims, box):
    """dim Z(B)_(a,b) for a, b <= box, in the rows a and columns b where Z(B) is not zero
    (blank for 0)."""
    dims = dict(dims)
    dims[(0, 0)] = 1
    rows = sorted({a for a, _ in dims})
    cols = sorted({b for _, b in dims})
    out = ["<table class='grid'><tr><th>a \\ b</th>"
           + "".join(f"<th>{b}</th>" for b in cols) + "</tr>"]
    for a in rows:
        out.append(f"<tr><th>{a}</th>" + "".join(f"<td>{dims.get((a, b), '')}</td>" for b in cols)
                   + "</tr>")
    out.append("</table>")
    return "".join(out)


# ------------------------------------------------------------------ the report

def report_html(res):
    """The result of explore.compute() as an HTML page."""
    out = [STYLE, "<div class='ozr'>"]
    if res.title:
        out.append(f"<h3>{to_html(res.title)}</h3>")
    for m in res.messages:
        out.append(f"<p class='muted'>{to_html(m)}</p>")
    if res.error and not res.relations:
        out.append(f"<p class='bad'>Check the parameters: {html.escape(res.error)}.</p>")
        if res.usage:
            out.append(f"<pre>{html.escape(res.usage)}</pre>")
        out.append("</div>")
        return "".join(out)

    o = res.oz
    rows = [("parameters of B (Table 8)", ", ".join(f"{s} = {v}" for s, v in res.point))]
    if o:
        rows.append(("PI", "yes: the parameters of Section 11 are roots of unity"))
    pi = res.pi
    if res.pi_degree is not None:
        if pi.get("lattice") is not None:
            rows.append(("PI degree", f"{res.pi_degree} = √[ℤ⁴ : Λ], Λ the central lattice of the "
                                      f"quantum torus of Lemma 11.19 (computed here)"))
            rows.append(("PI degree by the formula of the PI manuscript",
                         f"{pi['manuscript']}: {pi['formula']}", pi["agrees"]))
        elif pi.get("source") == "Corollary 11.18":
            rows.append(("PI degree", f"{res.pi_degree} = 9·ord(λ³) = 9·{pi['k']} (Corollary 11.18)"))
            rows.append(("possible values left by the PI manuscript",
                         f"{ex._one_of(pi['candidates'])} (n = lcm(3, ord λ³)): {res.pi_degree} is "
                         f"{'one of them' if pi['in_candidates'] else 'not one of them'}",
                         pi["in_candidates"]))
        else:
            rows.append(("PI degree", f"{res.pi_degree}, by the formula of the PI manuscript: "
                                      f"{pi['formula']}"))
        rows.append(("rank of B over Z(B) = PIdeg²", f"{res.rank}"))
        if "oz_bound" in pi:
            rows.append(("|Oz(B)| ≤ PIdeg²", f"{o['order']} ≤ {res.rank}", pi["oz_bound"]))
        if "ratio" in pi:
            rows.append(("PIdeg²/|Oz(B)| = [Q₀ : Z₀] = 27 (Corollary 11.18)",
                         f"{res.rank}/{o['order']} = {pi['ratio']}", pi["ratio"] == 27))
    elif pi.get("candidates"):
        rows.append(("PI degree", f"open in the PI manuscript: one of "
                                  f"{', '.join(map(str, pi['candidates']))} ({pi['formula']})"))
        if o and pi.get("possible") != pi["candidates"]:
            rows.append(("those with PIdeg² ≥ |Oz(B)|", ", ".join(map(str, pi["possible"]))))
    if o:
        exact = ("the bounds meet: upper bound from the center = group generated by "
                 f"conjugations by normal elements (box {res.box})") if o["exact"] else \
            f"not exact: {o['lower']} ≤ |Oz(B)| ≤ {o['upper']} (box {res.box})"
        rows += [("|Oz(B)|", f"{o['order']}: {exact}", o["exact"]),
                 ("Oz(B) ≅", ex.type_text(o["type"])),
                 ("|Oz(B) ∩ T|", f"{o['torus']}; [ℤ^r : Λ_Z] = {o['torus_index']} (Lemma 11.2)",
                  o["torus"] == o["torus_index"]),
                 ("classes of Γ = BD(B)/T met by Oz(B)", f"{o['gamma_classes']}"),
                 ("|Oz(B)| at the second prime", f"{o['second_prime_order']}",
                  o["second_prime_order"] == o["order"])]
    if res.nakayama is not None:
        rows += [("Nakayama automorphism ν_B (Table 2)", res.nakayama),
                 ("ν_B ∈ Oz(B) (Prop 11.7)", "yes" if res.nak_in_oz else "no", res.nak_in_oz),
                 ("Calabi–Yau", "yes" if res.calabi_yau else "no")]
    if res.box is not None and res.center_gens:
        rows.append(("generators of Z(B) found in the box",
                     f"{res.center_gens_total} (bidegrees a, b ≤ {res.box})"))
    if res.paper:
        rows.append(("the paper at this point", _words(res.paper_ref)))
    for label, expected, computed, ok in res.paper:
        rows.append((f"paper: {label}", f"{expected} (computed: {computed})", ok))
    out.append("<h4>Invariants</h4>" + _rows(rows))

    if res.relations:
        out.append("<h4>Relations</h4><table>" + "".join(
            f"<tr><td>{to_html(lhs)}</td><td>=</td><td>{to_html(rhs)}</td></tr>"
            for lhs, rhs in res.relations) + "</table>")
    if o:
        out.append("<h4>Ozone group</h4>")
        out.append(f"<p class='muted'>{to_html('An element is written (α(x1), α(x2) | β(y1), β(y2)).')}</p>")
        if res.generators:
            out.append(_table(["generators", "order"], res.generators))
        if res.elements:
            out.append(_table([f"the {len(res.elements)} elements", "order"], res.elements))
    if res.box is not None:
        out.append(f"<h4>Center: dim Z(B)<sub>(a,b)</sub> for a, b ≤ {res.box}</h4>")
        out.append("<p class='muted'>Only the rows and columns where Z(B) is not zero; blank "
                   "means 0.</p>" + _grid(res.center_dims, res.box))
        if res.center_gens:
            out.append(_table(["bidegree", "generator (first terms)", "terms"],
                              [(f"({a}, {b})", text, n) for a, b, text, n in res.center_gens]))
    if res.error:
        out.append(f"<p class='bad'>{html.escape(res.error)}.</p>")
    P1, P2 = res.primes or ("P", "P'")
    out.append(f"<p class='muted'>Computed over F<sub>{P1}</sub> and again over "
               f"F<sub>{P2}</sub>. ζ<sub>N</sub> is a fixed primitive N-th root of unity, all of "
               f"them powers of one generator (so ζ<sub>8</sub><sup>2</sup> = ζ<sub>4</sub>). A "
               f"coefficient gets a name only when the name gives the computed value at both "
               f"primes; [n] is its value in F<sub>{P1}</sub>. "
               f"{'Time: %.1f s.' % res.seconds if res.seconds else ''}</p>")
    out.append("</div>")
    return "".join(out)


def table_html(rows):
    """A list of Result.summary() rows as a table."""
    if not rows:
        return "<p>No points in the table yet.</p>"
    head = [k for k in rows[0] if k != "error"]
    return STYLE + "<div class='ozr'>" + _table(head, [[r[k] for k in head] for r in rows]) + "</div>"


def _display_html(text):
    try:
        from IPython.display import HTML, display
    except ImportError:
        return False
    display(HTML(text))
    return True


def show(name, params="", show_center=True):
    """Compute one point and show its report (as text outside a notebook)."""
    res = ex.compute(name, params, show_center=show_center)
    if not _display_html(report_html(res)):
        ex.print_report(res)
    return res


def compare(points, show_center=False):
    """points: (family, parameters) pairs.  Shows the comparison table and returns its rows."""
    rows = [ex.compute(name, params, show_center=show_center).summary() for name, params in points]
    if not _display_html(table_html(rows)):
        for r in rows:
            print(r)
    return rows


def write_csv(rows, path="ozone_comparison.csv"):
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


# ------------------------------------------------------------------ the 26 families

def _forms():
    """{family: {member: [sample specs]}}, member 'general' or a special member."""
    forms = {}
    for name, specs in ex.SAMPLES.items():
        for s in specs:
            forms.setdefault(name, {}).setdefault(s.get("special", "general"), []).append(s)
    return forms


FORMS = _forms()


def catalog_rows():
    rows = []
    for k in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        fam = FAMILIES[k]
        params = ", ".join(str(s) for s in fam.params)
        cons = "; ".join(f"{pretty(mp)} = 0" for mp in fam.minpoly.values())
        if k in ex.SAMPLES:
            keys = [x for x in FORMS[k]["general"][0] if x != "special"]
            pi = ", ".join(keys) + (f" ({MEANING[k]})" if MEANING.get(k) else "")
        else:
            pi = "none"
        cy = PD.CALABI_YAU[k]
        cy = "never" if cy is None else "; ".join(f"{pretty(e)} = 0" for e in cy)
        degree = ex.PI_FORMULAS.get(k, "— (never PI)")
        rows.append((k, params + (f" ({cons})" if cons else ""), pi, degree, cy, PD.GAMMA_ORDER[k]))
    return rows


CATALOG_HEAD = ("Family", "Parameters (Table 8)", "PI points: parameters of Section 11",
                "PI degree (PI manuscript; C: Corollary 11.18)", "Calabi–Yau (Table 3)",
                "order of Γ (Table 5)")


def catalog_markdown():
    lines = ["| " + " | ".join(CATALOG_HEAD) + " |", "|:-:|---|---|---|---|:-:|"]
    for row in catalog_rows():
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(lines)


def catalog():
    text = STYLE + "<div class='ozr'>" + _table(CATALOG_HEAD, catalog_rows()) + "</div>"
    if not _display_html(text):
        print(catalog_markdown())


# ------------------------------------------------------------------ the panel



def _split(spec_line):
    """'special=q=f=1, h=z4' -> ('q=f=1', {'h': 'z4'})."""
    member, values = "general", {}
    m = re.match(r"\s*special=(\S+?),\s*(.*)$", spec_line)
    if m:
        member, spec_line = m.group(1), m.group(2)
    for tok in re.split(r",\s*", spec_line.strip()):
        if "=" in tok:
            k, v = tok.split("=", 1)
            values[k.strip()] = v.strip()
    return member, values


class Panel:
    """Menus and buttons for explore.compute(): choose a family (and a special member),
    edit the parameters (an example is filled in), press Compute; add the result to the
    comparison table and export the table as CSV."""

    def __init__(self, family="G", csv_path="ozone_comparison.csv"):
        import ipywidgets as W
        self.W, self.csv_path = W, csv_path
        self.rows, self.current, self._busy = [], None, False
        label_w = {"description_width": "90px"}
        names = sorted(ex.SAMPLES)
        self.family = W.Dropdown(
            options=[(f"Family {k}: " + ", ".join(FORMS[k]["general"][0]), k) for k in names],
            value=family if family in names else "G", description="Family", style=label_w,
            layout=W.Layout(width="420px"))
        self.member = W.Dropdown(options=["general"], value="general", description="Member",
                                 style=label_w, layout=W.Layout(width="420px"))
        self.example = W.Dropdown(options=[""], value="", description="Example", style=label_w,
                                  layout=W.Layout(width="420px"))
        self.help = W.HTML()
        self.fields = W.VBox()
        self.center = W.Checkbox(value=True, description="generators of the center", indent=False)
        self.compute_btn = W.Button(description="Compute", button_style="success", icon="calculator")
        self.add_btn = W.Button(description="Add to comparison", icon="plus", disabled=True,
                                layout=W.Layout(width="180px"))
        self.csv_btn = W.Button(description="Export CSV", icon="download", disabled=True)
        self.clear_btn = W.Button(description="Clear table", icon="trash", disabled=True)
        self.status = W.HTML()
        self.result = W.HTML()
        self.table = W.HTML()
        self.links = W.Output()
        self.inputs = {}

        self.family.observe(self._on_family, names="value")
        self.member.observe(self._on_member, names="value")
        self.example.observe(self._on_example, names="value")
        self.compute_btn.on_click(self.run)
        self.add_btn.on_click(self.add)
        self.csv_btn.on_click(self.export)
        self.clear_btn.on_click(self.clear)

        self.widget = W.VBox([
            W.HTML("<h3 style='margin:4px 0'>Ozone groups of the PI algebras of Section 11</h3>"),
            self.family, self.member, self.example, self.help, self.fields, self.center,
            W.HBox([self.compute_btn, self.add_btn]), self.status, self.result,
            W.HTML("<h3 style='margin:12px 0 4px'>Comparison</h3>"),
            W.HBox([self.csv_btn, self.clear_btn]), self.table, self.links])
        self._on_family()
        self._show_table()

    # ---- state ----------------------------------------------------------------------------
    def params(self):
        values = ", ".join(f"{k}={w.value.strip()}" for k, w in self.inputs.items())
        if self.member.value != "general":
            return f"special={self.member.value}, {values}"
        return values

    def _pending(self, _=None):
        if self._busy:
            return
        self.current = None
        self.add_btn.disabled = True
        self.status.value = "<p>Parameters ready: press <b>Compute</b>.</p>"

    def _on_family(self, _=None):
        name = self.family.value
        members = list(FORMS[name])
        self._busy = True
        self.member.options = members
        self.member.value = members[0]
        self.member.layout.display = None if len(members) > 1 else "none"
        self._busy = False
        self._on_member()

    def _on_member(self, _=None):
        if self._busy:
            return
        name, member = self.family.value, self.member.value
        samples = FORMS[name][member]
        lines = [ex.spec_text(s) for s in samples]
        self._busy = True
        self.example.options = lines
        self.example.value = lines[0]
        self._busy = False
        cy = PD.CALABI_YAU[name]
        cy = "never" if cy is None else "; ".join(f"{pretty(e)} = 0" for e in cy)
        meaning = MEANING.get(name)
        self.help.value = (STYLE + "<div class='ozr muted'>"
                           + (f"<p>Parameters of the explorer: {to_html(meaning)}.</p>" if meaning else "")
                           + f"<p>Calabi–Yau members (Table 3): {to_html(cy)}. {VALUES_HELP}</p>"
                           + "</div>")
        self._fill(lines[0])

    def _on_example(self, _=None):
        if not self._busy and self.example.value:
            self._fill(self.example.value)

    def _fill(self, line):
        W = self.W
        _, values = _split(line)
        self.inputs = {}
        for k, v in values.items():
            t = W.Text(value=v, description=k, style={"description_width": "90px"},
                       layout=W.Layout(width="420px"))
            t.observe(self._pending, names="value")
            self.inputs[k] = t
        self.fields.children = tuple(self.inputs.values())
        self._pending()

    # ---- actions ----------------------------------------------------------------------------
    def run(self, _=None):
        self.status.value = "<p>Computing…</p>"
        self.add_btn.disabled = True
        try:
            res = ex.compute(self.family.value, self.params(), show_center=self.center.value)
        except Exception as exc:          # report it in the panel instead of a traceback
            self.current = None
            self.status.value = f"<p class='bad'>Error: {html.escape(repr(exc))}</p>"
            return None
        self.result.value = report_html(res)
        self.current = res if res.oz else None
        self.add_btn.disabled = self.current is None
        if res.oz:
            verdict = "agrees with the paper" if res.agrees else "DIFFERS from the paper"
            self.status.value = (f"<p>Done in {res.seconds:.1f} s: |Oz(B)| = {res.oz['order']}, "
                                 f"{verdict}.</p>")
        else:
            self.status.value = "<p>See the message below.</p>"
        return res

    def add(self, _=None):
        if self.current is None:
            return
        row = self.current.summary()
        key = {k: v for k, v in row.items() if k != "seconds"}
        if any({k: v for k, v in r.items() if k != "seconds"} == key for r in self.rows):
            self.status.value = "<p>This point is already in the table.</p>"
        else:
            self.rows.append(row)
            self.status.value = "<p>Added to the comparison table.</p>"
        self._show_table()

    def export(self, _=None):
        if not self.rows:
            return None
        path = write_csv(self.rows, self.csv_path)
        try:
            from google.colab import files
        except ImportError:
            from IPython.display import FileLink, display
            self.links.clear_output()
            with self.links:
                display(FileLink(str(path)))
        else:
            files.download(str(path))
        self.status.value = f"<p>Saved {html.escape(path.name)}.</p>"
        return path

    def clear(self, _=None):
        self.rows = []
        self.links.clear_output()
        self._show_table()

    def _show_table(self):
        self.table.value = table_html(self.rows)
        self.csv_btn.disabled = self.clear_btn.disabled = not self.rows


def open_panel(family="G", show=True):
    """Show the panel (in Jupyter or Colab) and return it."""
    panel = Panel(family)
    if show:
        from IPython.display import display
        display(panel.widget)
    return panel
