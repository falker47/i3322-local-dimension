Ancillary files of "The maximum of the I3322 Bell inequality up to local dimension twelve".

Python 3 (run with Python 3.14).  The programs of the proof use the standard library only.

Proof (exact arithmetic; verify_five_pairs.py, verify_families.py and verify_contact.py: interval arithmetic;
verify_contact_second.py: integers with error bounds):
  python verify_upper_cert.py upper_bound_d3.json                                           checks the certificate of Lemma 7; prints VERIFIED
  python verify_strategy.py lower_bound_strategy_d3.json                                    checks the strategy with I3322 = 1/4 in C^3 x C^3
  python verify_strategy.py lower_bound_strategy_d2.json                                    the same strategy on two qubits
  python verify_chain_cert.py chains_n11.json                                               checks the certificate of Lemma 12 (open chains); prints VERIFIED
  python verify_strategy.py lower_bound_strategy_d12.json                                   checks the strategy with I3322 > 1/4 in C^12 x C^12
  python two_angle_witness.py                                                               the example of Section 12 (bound above 5/4 with two angles)
  python verify_strategy.py lower_bound_strategy_d30.json                                   checks the strategy with I3322 > 1/4 in C^30 x C^30 (Section 8)
  python verify_gap_theorem.py lower_bound_strategy_d12.json lower_bound_strategy_d30.json  rechecks the algebra in the proof of Theorem 13 and the spectra quoted in Section 8; prints VERIFIED
  python verify_gap_theorem.py --selftest                                                   the same checks must fail for wrong constants
  python verify_labels.py label_weights.json                                                checks the weights for Theorem 15 and the chains for Proposition 16 (Section 9); prints VERIFIED
  python verify_labels_second.py label_weights.json                                         the same with an independent program; prints VERIFIED
  python verify_five_pairs.py five_pairs.json --jobs 3                                      checks the certificate of Lemma 31 (Section 10); prints VERIFIED; 1 min
  python verify_five_pairs_second.py five_pairs.json --jobs 3                               the same with an independent program (proofs in verify_five_pairs_second.md); prints VERIFIED; 1 min
  python verify_strategy.py lower_bound_strategy_d13.json                                   checks the strategy with I3322 > 1/4 + 1/5000 in C^13 x C^13 (Section 11)
  python verify_families.py families.json --jobs 3                                          checks the certificate of Lemma 37 (Section 11); prints VERIFIED; 2 min
  python verify_families_second.py families.json --jobs 3                                   the same with an independent program; prints VERIFIED; 3 min
  python verify_contact.py contact_family.json                                              checks the certificate of Lemmas 32 and 40 (Section 11); prints VERIFIED; 10 s
  python verify_contact_second.py contact_family.json                                       the same with an independent program; prints VERIFIED; 3 s

Not part of the proof (floating point; need numpy, and scipy except gen_chain_cert.py):
  python gen_upper_cert.py new_certificate.json                          writes a certificate for Lemma 7, to be checked with its verifier
  python gen_chain_cert.py new_chain_certificate.json                    the same for Lemma 12
  python sanity_numeric.py upper_bound_d3.json                           cross-checks: the see-saw of Section 5, the chain values of Section 7
  python relax_primal.py 2 300 0 none none                               the search quoted in Section 12
  python gap_theorem_check.py                                            tests of Theorem 13 quoted in Section 8 (also needs sympy; 7 min)
  python gap_theorem_check.py chains 12 20 30                            Section 8, chains with a lower bound on the parameters of Bob; 4 min
  python universal_multipliers.py one 0.52 1 0.52 1 41 1,-1              Section 8, room in part (a)
  python universal_multipliers.py one 0.76 1 0.76 1 41 1,0,-1            Section 8, room in part (b)
  python universal_multipliers.py one 0.76 1 0 1 41 1,-1 1,0,-1          Section 8, room in part (c)
  python cs_region_d4.py                                                 the map of two pairs per party quoted in Section 12; 4 min
  python seesaw_dim.py 4 2000                                            the see-saw quoted in Section 12, here about 2000 random starts with d = 4
  python gen_five_pairs.py new_five_pairs.json five_pairs.json --jobs 3  writes a certificate for Lemma 31, to be checked with its verifiers (also needs casadi); 7 min
  python check_weights.py five_pairs.json                                Section 10: the matrix weight in floating point, and the example of Proposition 20; 1 min
  python chain.py                                                        the best open chains with 11, 12 and 13 vertices (Sections 7, 11 and 12)
  python gen_families.py new_families.json families.json                 writes a certificate for Lemma 37, to be checked with its verifiers (also needs casadi, and up to 3 GB; with --jobs N for each job)
  python write_contact.py new_contact_family.json uw_H.json              writes the numbers of contact_family.json (also needs mpmath)

The "statement" field of upper_bound_d3.json calls Lemma 7 of the paper "Lemma D".
verify_five_pairs.py and verify_five_pairs_second.py quote the paper with the title of its seventh version (arXiv v3);
the numbers of its lemmas and equations are the same.
gen_u3.py and ipm.py are the programs that found the numbers of uw_H.json; their first lines say how to run them (they need casadi).
