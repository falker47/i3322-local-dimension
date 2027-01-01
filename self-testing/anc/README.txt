Ancillary files of the article "The I3322 Bell inequality: exact asymptotics in the local dimension and self-testing in
infinite dimension" by Maurizio Falconi. The numbers of sections, theorems, tables and equations are those of the
article.

Programs of the proofs: Python 3.8 or later, standard library only (run with Python 3.12 and 3.14). Start them in this
folder. The last line of the output is VERIFIED; if a statement fails, the program stops with an error.

  python check_critical.py    the interval (16) for I*, Lemma 9 and the inequalities of Table 3;
                              reads critical.json; less than 1 s
  python check_unique.py      the statements of Section 7: the bounds (33), (i)-(iii); uses check_critical.py; 4 s
  python check_rate.py        digits of the constants of Theorem 1 with proved error bounds; only the numbers in
                              Corollary 2 use them; reads rate.json, uses the two other programs; less than 1 s

Not part of the proofs (floating point):

  python chains.py            Table 1 and the distance 0.35 in Section 2.4 (needs numpy and scipy); 4 s
  python ideal.py             Table 2 and the numbers in Corollary 5 and Appendix A, with 90 digits (needs mpmath);
                              less than 1 s
  python fig_chain.py         writes fig_chain.pdf and fig_loss.pdf, Figures 1 and 2 (needs numpy, scipy and
                              matplotlib); 20 s
  python gen_critical.py      writes critical.json (needs numpy); 2 s
  python gen_rate.py          writes rate.json; less than 1 s
