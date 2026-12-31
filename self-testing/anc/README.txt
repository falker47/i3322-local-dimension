Ancillary files of "The I3322 Bell inequality self-tests an infinite-dimensional strategy".

Programs of the proof (Python 3, standard library only; run with Python 3.14 and 3.12). The last line of each is VERIFIED;
if a check fails, the program stops with an error.

  python check_critical.py    the bounds of I*, Lemma 8 and the inequalities between the constants (Sections 3 and 4); reads
                              critical.json; less than 1 s
  python check_unique.py      the statements of Section 8; uses the intervals of check_critical.py; 4 s

Not part of the proof (floating point):

  python gen_critical.py      writes critical.json (needs numpy); 2 s
  python ideal.py             the numbers of Table 1 and of Corollary 3, with 90 digits (needs mpmath); 1 s
