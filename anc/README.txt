Ancillary files of "The maximum of the I3322 Bell inequality up to local dimension four is 1/4".

Python 3 (run with Python 3.14).  The programs of the proof use the standard library only.

Proof (exact arithmetic):
  python verify_upper_cert.py upper_bound_d3.json                                           checks the certificate of Lemma 7; prints VERIFIED
  python verify_strategy.py lower_bound_strategy_d3.json                                    checks the strategy with I3322 = 1/4 in C^3 x C^3
  python verify_strategy.py lower_bound_strategy_d2.json                                    the same strategy on two qubits
  python verify_chain_cert.py chains_n11.json                                               checks the certificate of Lemma 12 (open chains); prints VERIFIED
  python verify_strategy.py lower_bound_strategy_d12.json                                   checks the strategy with I3322 > 1/4 in C^12 x C^12
  python two_angle_witness.py                                                               the example of Section 10 (bound above 5/4 with two angles)
  python verify_strategy.py lower_bound_strategy_d30.json                                   checks the strategy with I3322 > 1/4 in C^30 x C^30 (Section 8)
  python verify_gap_theorem.py lower_bound_strategy_d12.json lower_bound_strategy_d30.json  rechecks the algebra in the proof of Theorem 13 and the spectra quoted in Section 8; prints VERIFIED
  python verify_gap_theorem.py --selftest                                                   the same checks must fail for wrong constants
  python verify_d4_cert.py upper_bound_d4.json                                              checks the certificate of Lemma 21 (local dimension four); prints VERIFIED; 15 s

Not part of the proof (floating point; need numpy, and scipy except gen_chain_cert.py, gen_d4_cert.py and attack_d4.py):
  python gen_upper_cert.py new_certificate.json                  writes a certificate for Lemma 7, to be checked with its verifier
  python gen_chain_cert.py new_chain_certificate.json            the same for Lemma 12
  python sanity_numeric.py upper_bound_d3.json                   cross-checks: the see-saw of Section 5, the chain values of Section 7
  python relax_primal.py 2 300 0 none none                       the search quoted in Section 10
  python gap_theorem_check.py                                    tests of Theorem 13 quoted in Section 8 (also needs sympy; 7 min)
  python gap_theorem_check.py chains 12 20 30                    Section 8, chains with a lower bound on the parameters of Bob; 4 min
  python universal_multipliers.py one 0.52 1 0.52 1 41 1,-1      Section 8, room in part (a)
  python universal_multipliers.py one 0.76 1 0.76 1 41 1,0,-1    Section 8, room in part (b)
  python universal_multipliers.py one 0.76 1 0 1 41 1,-1 1,0,-1  Section 8, room in part (c)
  python cs_region_d4.py                                         the map of two pairs per party quoted in Section 10; 4 min
  python seesaw_dim.py 4 2000                                    the see-saw of Table 3, here about 2000 random starts with d = 4
  python gen_d4_cert.py new_d4_certificate.json                  writes a certificate for Lemma 21, to be checked with its verifier
  python attack_d4.py upper_bound_d4.json                        Section 9: looks for a violation of the inequalities behind Theorem 15; 1 min

The "statement" field of upper_bound_d3.json calls Lemma 7 of the paper "Lemma D".
