# graded-aut-14641

Computational checks for the paper

> James Gómez and Helbert Venegas,
> *Graded automorphisms, reflections and Nakayama automorphisms of double
> extension regular algebras of type (14641)*, 2026 (in preparation).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jamesgomez-sys/graded-aut-14641/blob/main/notebooks/paper_checks.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25333770.svg)](https://doi.org/10.5281/zenodo.25333770)

The paper studies the 26 families A–Z of double extension regular algebras of
type (14641) of Zhang and Zhang, over an algebraically closed field of
characteristic zero. This repository recomputes the tables of the paper and
its computational statements by independent calculations. It contains code
and the data of the tables, transcribed from the manuscript. The manuscript
itself is not included.

## Running the checks

Requires Python 3.10 or later, NumPy and SymPy.

```
python -m pip install -r requirements.txt
python run_all.py --quick     # reduced run, about 3 minutes (used by the CI)
python run_all.py             # full run, about 5 minutes
```

Every script in `checks/` can also be run alone. Options common to all of them:
`--quick`, `--quiet` (print failures only), `--seed N` (other random points),
`--families S,Q,R` (a subset of the families). The output of a full run is in
[`logs/full_run.txt`](logs/full_run.txt). The full run performs 4336
checks with no failure.

### In the browser

The notebook [`notebooks/paper_checks.ipynb`](notebooks/paper_checks.ipynb)
runs the same checks in the order of the paper, one section per script, and
needs no installation: open it with the *Open in Colab* button above and
choose *Runtime → Run all*. By default it performs the full run (4336 checks,
about five minutes on our machine and longer on a free Colab machine); its
options are those of the scripts (`QUICK`, `SEED`, `VERBOSE`, `FAMILIES`), and
`QUICK = True` gives the reduced run of the continuous integration. It opens
with a catalogue of the 26 families (parameters, PI points, Calabi–Yau
members, the group Γ). After the checks it prints the relations of one family
and runs every check for that family alone; its last sections are interactive
(see below): a form that computes one algebra at chosen parameters, a panel
with menus and buttons (choose a family and an example, edit the parameters,
press *Compute*, collect several points in a comparison table and export it as
CSV), and a cell for computations of your own in the algebra at a chosen point.

### One algebra at chosen parameters

`explore.py` computes the algebra of one of the 22 families of Section 11 at
parameters you choose, with the method of check 08:

```
python explore.py G "p=z4, h=p^-1, f=1"
python explore.py K "q=1, f=z3, h=1"
python explore.py L "special=q=f=1, h=z4"
python explore.py N                      # parameters of N, with examples
```

It prints the relations at that point; the center in the bidegrees (a, b)
with a, b <= box and the algebra generators of the center found there; the
ozone group (order, isomorphism type, intersection with the torus,
generators), exact when the upper bound from the center meets the lower bound
from normal elements; the Nakayama automorphism (Table 2), whether it lies in
the ozone group and whether the algebra is Calabi–Yau; and the comparison with
Table 7. The parameters are those of the sample points of check 08 (for
instance (rho1, rho2) for M, O and P), and must be roots of unity of order at
most 12 (except f in G): `zN` is a primitive N-th root of unity, `zN^k` its
k-th power, `i` is `z4`, and multiples such as `-z3` or `2*z8^3` are allowed.
Everything is computed over two primes; a coefficient is named (a fraction,
a root of unity, or an element of Q(zeta_N) with small coefficients) only when
the name gives the computed value at both primes, and is printed as `[n]`,
its value in F_P, otherwise. The exit status is 0 when the ozone group is
exact and agrees with Table 7.

**PI degree.** The report gives the PI degree from the formulas of the PI
manuscript (J. Gómez and H. Venegas, *Polynomial identities and primitivity in
double extension regular algebras of type (14641)*, in preparation), written in
the parameters above, and the rank PIdeg² of B over its center. For C that
manuscript leaves the degree open among n, 3n and 9n, with n = lcm(3, ord λ³);
the paper determines it, PIdeg C(p, h) = 9·ord(λ³) (Corollary 11.18), and the
report gives this value, says which of the three it is, and checks that
PIdeg²/|Oz(B)| = 27, the degree [Q0 : Z0] of Corollary 11.18. The other formulas
are taken from the manuscript, as implemented in its companion code
([helbertvenegas/Primitivity-](https://github.com/helbertvenegas/Primitivity-),
version 0.3.0), and they are not recomputed here, with one exception: for D and
G the PI degree is also computed, as √[Z^4 : Λ] with Λ the central lattice of
the quantum torus of Lemma 11.19, and the two values are compared (they agree
at all 4396 points with N ≤ 24 that were tried). The transcription was checked
against the 84 degrees computed by that companion code from its torus models
(the cases with orders dividing P − 1) and against its formulas at 5936 random
points. As a consistency check, every report tests |Oz(B)| ≤ PIdeg²: at the
sample points the elements of Oz(B) are conjugations by normal elements (check
08), and the K-span of these normal elements has dimension |Oz(B)| over the
fraction field K of the center, inside a division algebra of dimension PIdeg²
over K.

In a notebook, `explore_panel.py` shows the same data as a page and adds the
panel (it needs `ipywidgets`, which Colab has):

```python
import explore, explore_panel
explore_panel.show("G", "p=z4, h=p^-1, f=1")     # the report as a page
explore_panel.open_panel()                         # menus, Compute, comparison, CSV
pt = explore.point("K", "q=1, f=z3, h=1")          # the algebra, for your own products
x1, x2, y1, y2 = pt.gens; print(y2 * x2, pt.is_central(x1))
```

## What is checked

Numbers of theorems, tables and equations refer to the final manuscript version
of 17 December 2026 (they are the same as in the version of 3 December 2026).

| Paper | Script | Method |
|---|---|---|
| Table 8 (the data P, Q, S0 of each family); PBW basis and Hilbert series (1−t)⁻⁴; dim W_i = 1, 4, 6, 4, 1 (Lemma 4.1); the mixed relations displayed in Sections 2, 9, 10, 11 | `check_01_presentation.py` | Diamond lemma, exactly in the parameters (all four overlap ambiguities, both roots of p²+1, p²+p+1, q²+1); ranks over F_P |
| Table 1 and Theorem 5.1: the blocks Σ_ij, M_st, their commutators and commutants | `check_02_blocks.py` | Exact (SymPy) |
| Table 2 (Proposition 7.1, Remarks 7.2, 7.5), Table 3 (Corollary 7.4), Proposition 8.3, Table 4 (Theorem 8.4) | `check_03_nakayama.py` | Exact from Table 8, loci compared by Gröbner bases; independently, the Nakayama automorphism from the twisted superpotential spanning W_4, over F_P |
| Section 9, Proposition 9.4, Table 9 (Appendix A, 226 coefficient equations and their determinants and chains), Theorem 10.3(i) | `check_04_derivations.py` | Exact PBW computations; over F_P, d = d_0 is the Lie algebra of the identity component |
| Section 10: Tables 5 and 6, Corollaries 10.6 and 10.12, Theorems 10.7 and 10.8, Proposition 10.10, Proposition 10.15, Remarks 10.9 and 10.16 | `check_05_groups.py` | Generators checked exactly; group orders and plane interchanges by exhaustive enumeration over small prime fields |
| Sections 4–6: Lemma 4.1, Proposition 4.2, Theorem 5.1, Theorem 6.1, Proposition 6.3, Corollary 6.5 | `check_06_reflections.py` | Graded traces on the PBW basis; classification of the quasi-reflections by enumeration over a small field; Molien series of fixed rings against the stated generators in degrees ≤ 6 |
| Section 11: the displayed relations, the normal elements and their conjugations, the central elements used in the proofs, the crossed-product data for B, K, L and N(f=0) | `check_07_ozone_identities.py` | PBW normal form over F_P at random and at PI points; exact calculus of Laurent monomials for the families with monomial relations |
| Section 11: Table 7, Propositions 11.11–11.30, 11.33, 11.35, 11.36, Proposition 11.7, Remark 11.8, Theorem 11.4, Remarks 11.21 and 11.31 | `check_08_ozone_groups.py` | The ozone group computed from its definition at 137 PI parameter points in the 22 PI families (10 of them special members), at two primes |

### The ozone groups (check 08)

At a point where B is PI, the ozone group Oz(B) = Aut_{Z(B)}(B) is computed
without using the arguments of Section 11:

* **upper bound**: by [CGWZ25, Lemma 1.9] (Remark 11.1), Oz(B) lies in the
  group BD(B) of graded automorphisms preserving both planes. The script
  computes the center Z(B) in every bidegree (a, b) with a, b ≤ box and the
  group S_box of elements of BD(B) that fix these components. The torus part is
  found with the Smith normal form of the weight lattice;
* **lower bound**: conjugation by a bihomogeneous normal element fixes Z(B).
  The script searches normal elements in low bidegrees, and H is the group
  generated by their conjugations.

Then H ⊆ Oz(B) ⊆ S_box, and at every sample point H = S_box. The group obtained
is compared with the order in Table 7, the torus part and the class Γ_Z stated
in Section 11, the isomorphism type (Propositions 11.33, 11.35, 11.36 and the
individual propositions), the Nakayama automorphism (Proposition 11.7), Theorem
11.4, the explicit ozone automorphisms written in the proofs, and, for D and G,
the description of Proposition 11.20 by the lattice of the quantum torus of
Lemma 11.19 and the values of Remark 11.21.

## What the computations show, and what they do not

* **Exact checks** (SymPy, and the PBW engine over Q(parameters) with the
  algebraic parameters adjoined) verify identities in the parameters. They
  depend on the code and on the transcription of the tables. The
  transcription is cross-checked: Table 8 against the relations displayed in
  the text, Table 2 against Table 8 through Proposition 7.1, and so on.
* **Random points over F_P** (P = 10100161, 10180801, 10241281, all ≡ 1 mod
  20160) test identities between polynomials in the parameters. A false
  identity of degree d survives a random point with probability at most d/P,
  and several independent points are used.
* **Enumeration over small prime fields** (P between 37 and 337) counts the
  F_P-points of the groups, for instance |BD(B)(F_P)| = |BD(B)°(F_P)|·|Γ|.
  Agreement at several primes and points is strong evidence. It is not a proof
  over an algebraically closed field: a component not defined over F_P would
  be missed.
* **Ozone groups** are computed exactly in the reduction modulo P of the
  algebra over a cyclotomic field, at roots of unity of order at most 12.
  Outside finitely many primes P, the same inequalities H ⊆ Oz(B) ⊆ S_box
  hold over ℂ, so Oz(B) is determined at that parameter point; two primes are
  used. Only the sampled parameters are tested.
* **Not checked**: the PI property and the PI degrees (taken from the earlier
  paper on the PI property, and for C from Corollary 11.18), statements about
  members that are not PI, the invariant factors of Oz(K), the fixed rings of
  ozone groups (Proposition 11.9, Corollary 11.38, Proposition 11.40), and the
  crossed-product criteria inside the proofs for M, N, O, P, W and Z, which are
  checked only through their consequences.

## Conventions

* Generators x1, x2 (the plane V_x) and y1, y2 (the plane V_y), with
  x2 x1 = q12 x1 x2 + q11 x1², y2 y1 = p12 y1 y2 + p11 y1² and
  y_i x_s = Σ a_ijst x_t y_j. The matrix Σ = (a_ijst) is h·S0, except in N
  where Σ = S0 (Table 8).
* Matrices act on rows: u(x_s) = Σ_t U_st x_t, so the composition g∘g' has
  matrix G'G. An element of BD(B) is written (α | β) with α acting on V_x and
  β on V_y, and (a, b) denotes a·I_{V_x} ⊕ b·I_{V_y}.
* For a normal element n, the conjugation Ad_n is given by n v = Ad_n(v) n.

## Layout

```
zz14641/            library
  families.py       the 26 families (Table 8)
  paper_data.py     Tables 2-7 transcribed from the paper
  appendix_a.py     Table 9 transcribed from the paper
  fields.py         prime fields and modular linear algebra
  coeffs.py         exact and modular coefficient arithmetic
  algebra.py        PBW normal form
  bigraded.py       multiplication operators on bigraded components
  quadratic.py      relation spaces, Koszul spaces, Nakayama automorphism
  ideals.py         parameter loci with Groebner bases
  derivations.py    degree-zero derivations
  autos.py          enumeration of block-diagonal automorphisms
  ozone.py          upper and lower bounds for ozone groups
  laurent.py        Laurent monomials for families with monomial relations
checks/             the eight checks
notebooks/          paper_checks.ipynb: the checks in the order of the paper (Colab)
explore.py          one algebra of Section 11 at chosen parameters
explore_panel.py    its report as a page, the interactive panel, the catalogue
run_all.py          runs all checks and prints a summary
logs/full_run.txt   output of the full run
```

## Use of AI

The code of this repository, the transcription of the tables and the notebook
were written with an AI assistant (Claude, by Anthropic), at the request and
under the supervision of the authors. All the computations and all the
theorems of the paper were verified by hand by the authors; these checks are
an additional, independent verification by computer. The authors take full
responsibility for the content of the repository.

## Citation and license

Please cite the paper; see [`CITATION.cff`](CITATION.cff). Version V.2 of
this repository, which accompanies the final manuscript (17 December 2026), is
archived at Zenodo: https://doi.org/10.5281/zenodo.25333770. The code is
released under the MIT license.

References: [ZZ09] J. J. Zhang and J. Zhang, *Double extension regular
algebras of type (14641)*, J. Algebra 322 (2009). [CGWZ25] K. Chan,
J. Gaddis, R. Won and J. J. Zhang, *Ozone groups of Artin–Schelter regular
algebras satisfying a polynomial identity*, Math. Z. 310 (2025).
