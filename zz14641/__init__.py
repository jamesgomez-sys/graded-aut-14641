"""Computational companion to

    J. Gomez and H. Venegas,
    "Graded automorphisms, reflections and Nakayama automorphisms of
     double extension regular algebras of type (14641)".

The package encodes the 26 Zhang--Zhang families A--Z (Table 8 of the
paper) and provides

* an exact PBW normal-form engine for the algebras (any coefficient field:
  prime fields F_p, or exact rational-function fields built with SymPy);
* fast bigraded linear algebra over F_p (centers, normal elements);
* tools for quadratic algebras (relation spaces, Koszul spaces W_i,
  twisted superpotentials and Nakayama automorphisms, derivations);
* enumeration of block-diagonal automorphisms and plane interchanges.

The scripts in ``checks/`` use these tools to re-derive the tables and the
computational statements of the paper.
"""

__version__ = "1.0.0"
