# The maximum of the I3322 Bell inequality up to local dimension four is 1/4

Maurizio Falconi, December 2026. ORCID [0009-0005-3162-3651](https://orcid.org/0009-0005-3162-3651)

Preprint, not peer reviewed: [`beta3_i3322_v4.pdf`](beta3_i3322_v4.pdf)

The I3322 inequality is the simplest bipartite Bell inequality after CHSH. The paper proves that its maximum for local dimension at most four is 1/4, the same as for qubits. The bound also holds for every state of Schmidt number at most four, so a value above 1/4 certifies Schmidt number at least five. The case of qutrits has a separate, simpler proof. The proofs use two certificates, of 904 boxes for dimension three and of 8989 boxes for dimension four, that short programs check in exact arithmetic.

## Versions

- Version 4, 23 December 2026: local dimension four (Section 9) and one more reference. This is the version in this folder.
- Version 3, 23 December 2026: "The maximum of the I3322 Bell inequality for qutrits is 1/4", local dimension three only. It is in commit [`7f4ed41`](https://github.com/falker47/i3322-qutrits/tree/7f4ed416b7cc11faeb117e1a1197a4c8bbfddcfe).

Versions 1 and 2 were not published.

## Contents

- `beta3_i3322_v4.pdf`: the paper
- `beta3_i3322_v4.tex`, `fig_tiling.tex`: LaTeX source of the paper and its figure
- `anc/upper_bound_d3.json`: certificate of Lemma 7 (local dimension three, 904 boxes)
- `anc/chains_n11.json`: certificate of Lemma 12 (open chains)
- `anc/upper_bound_d4.json`: certificate of Lemma 21 (local dimension four, 8989 boxes)
- `anc/lower_bound_strategy_d2.json`, `_d3.json`, `_d12.json`, `_d30.json`: strategies in local dimension 2, 3, 12 and 30
- `anc/verify_*.py`, `anc/two_angle_witness.py`: the programs that check them
- the other programs in `anc/`: generators and numerical cross-checks, which are not part of the proof
- `SHA256SUMS.txt`: digests of all the files above

`anc/README.txt` lists every program with its command.

## Running the checks

The checks need Python 3 and its standard library only. They use exact arithmetic. They were run with Python 3.12, 3.13 and 3.14 on Windows.

From the folder `anc`:

| Command | Expected output |
|---|---|
| `python verify_upper_cert.py upper_bound_d3.json` | `VERIFIED` (Lemma 7) |
| `python verify_strategy.py lower_bound_strategy_d3.json` | `VERIFIED: I3322 = 1/4` |
| `python verify_strategy.py lower_bound_strategy_d2.json` | `VERIFIED: I3322 = 1/4` |
| `python verify_chain_cert.py chains_n11.json` | `VERIFIED` (Lemma 12) |
| `python verify_strategy.py lower_bound_strategy_d12.json` | `VERIFIED: I3322 > 1/4 + 3/50000` |
| `python two_angle_witness.py` | `Phi > 5/4: True` |
| `python verify_strategy.py lower_bound_strategy_d30.json` | `VERIFIED: I3322 > 1/4 + 1/25000` |
| `python verify_gap_theorem.py lower_bound_strategy_d12.json lower_bound_strategy_d30.json` | `VERIFIED` (algebra of Theorem 13) |
| `python verify_gap_theorem.py --selftest` | `SELFTEST PASSED` |
| `python verify_d4_cert.py upper_bound_d4.json` | `VERIFIED` (Lemma 21) |

Each command ends with exit code 0. On a laptop the last one takes 10 to 15 seconds and the whole list less than 30 seconds.

The SHA-256 digests of the three certificates, also printed in the paper, are

    71df1e3f11852f67a3266198b3c356d4d02dab358dc38173ebd0b33087969fdd  upper_bound_d3.json
    d2bedc4a36fd57b2544576a5b5a25d3be85ee4107fcd247eb7968e1daf9b08e8  chains_n11.json
    da7019ee66e275264a14398f9f0be064a23ca631cd5c5f4f33f125428e8457a0  upper_bound_d4.json

## Building the PDF

Run `pdflatex beta3_i3322_v4` three times in the main folder.

## Use of AI

The proofs, the programs and a first version of the text were produced by the AI system Claude (Anthropic), working from a research brief written by the author, who directed the work. The same system searched the literature and compared the citations with their sources. The author has checked by hand all the arguments of the paper and has run the verifiers of the three certificates, of the strategies and of the algebra of Theorem 13. The author takes full responsibility for the content of the paper.

## Licence

[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0).
