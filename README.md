# The maximum of the I3322 Bell inequality

Maurizio Falconi, December 2026 to January 2027. ORCID [0009-0005-3162-3651](https://orcid.org/0009-0005-3162-3651)

Two preprints, not peer reviewed:

1. "The maximum of the I3322 Bell inequality up to local dimension twelve": [`beta3_i3322_v8.pdf`](beta3_i3322_v8.pdf). Earlier versions are on arXiv: [2612.40716](https://arxiv.org/abs/2612.40716).
2. "The I3322 Bell inequality: exact asymptotics in the local dimension and self-testing in infinite dimension", 1 January 2027: [`self-testing/i3322_selftest.pdf`](self-testing/i3322_selftest.pdf). It is not on arXiv yet. It replaces "The I3322 Bell inequality self-tests an infinite-dimensional strategy" of 31 December 2026, which is in commit [`b2bd4fd`](https://github.com/falker47/i3322-local-dimension/tree/b2bd4fdcd9637397f7ba7d1b5626c8dcc05334a0).

The I3322 inequality is the simplest bipartite Bell inequality after CHSH, and its maximal quantum value I\* = 0.2508753845… is not attained in finite dimension. Let β_k be its maximum when both local dimensions are at most k.

The first paper proves that

- β_k = 1/4 for 2 ≤ k ≤ 11;
- β₁₂ = 0.2500643651…, the value of an open chain with twelve Schmidt coefficients, and β_k > β₁₂ for k ≥ 13.

So a value above 1/4 certifies Schmidt number at least twelve, a value above β₁₂ at least thirteen, and both numbers are the best possible. The proofs use five certificates. The programs in `anc` check them with rational numbers or integers, and the three certificates of Sections 10 and 11 have two independent verifiers each.

The second paper proves that

- I\* − β_k = (c + o(1)) ρᵏ for k → ∞, with ρ = 0.9275645797…, an explicit function of I\*, and with c = 0.0026466… for odd k and c = 0.0026540… for even k. So the least local dimension in which the value I\* − ε can be reached is 13.2991… × ln(1/ε) up to a bounded error; that this dimension is sufficient was already known;
- the optimal strategy is unique: up to local isometries, every strategy with the value I\* is the known infinite chain, and a similar statement holds in the commuting-operator model. So I3322 self-tests a state with infinitely many Schmidt coefficients;
- this is robust: a strategy with the value I\* − ε is within O(√ε) of the optimal one, in any dimension.

Two finite steps of its proofs are checked by the programs in `self-testing/anc`, in integer arithmetic.

## Versions of the first paper

- Version 8, 30 December 2026: the exact value in local dimension twelve (Section 11). This is the version in this folder. On 1 January 2027 one passage in the introduction, one in the discussion and two references were added, on work by others of 31 December 2026; no result or proof changed, and the text of 30 December is in commit [`e0129db`](https://github.com/falker47/i3322-local-dimension/tree/e0129db99bb6bbba66ac7079ba55ddf3aa5ca40b). It is not on arXiv yet; the date in the text, January 2027, is that of the planned arXiv version.
- Version 7, 29 December 2026: β_k = 1/4 up to local dimension eleven. It is [arXiv:2612.40716v3](https://arxiv.org/abs/2612.40716v3).
- Version 6, 28 December 2026: up to local dimension six. It is [arXiv:2612.40716v2](https://arxiv.org/abs/2612.40716v2).
- Version 4, 23 December 2026: up to local dimension four. It is [arXiv:2612.40716v1](https://arxiv.org/abs/2612.40716v1) and commit [`70f73d7`](https://github.com/falker47/i3322-local-dimension/tree/70f73d78e0182d157badaee2aaae1a43cfbfedac).
- Version 3, 23 December 2026: qutrits only. It is in commit [`7f4ed41`](https://github.com/falker47/i3322-local-dimension/tree/7f4ed416b7cc11faeb117e1a1197a4c8bbfddcfe).

Versions 1, 2 and 5 were not published.

## Contents

First paper:

- `beta3_i3322_v8.pdf`: the paper
- `beta3_i3322_v8.tex`, `fig_tiling.tex`: LaTeX source of the paper and its figure
- `anc/upper_bound_d3.json`: certificate of Lemma 7 (local dimension three)
- `anc/chains_n11.json`: certificate of Lemma 12 (open chains)
- `anc/five_pairs.json`: certificate of Lemma 31 (at most five pairs for one party, Section 10)
- `anc/families.json`, `anc/contact_family.json`: certificates of Lemma 37 and of Lemmas 32 and 40 (Section 11)
- `anc/label_weights.json`: weights for Theorem 15
- `anc/lower_bound_strategy_d2.json`, `_d3.json`, `_d12.json`, `_d13.json`, `_d30.json`: strategies in local dimension 2, 3, 12, 13 and 30
- `anc/verify_*.py`, `anc/two_angle_witness.py`: the programs that check them
- the other programs and files in `anc/`: generators and numerical cross-checks, which are not part of the proof

Second paper, in `self-testing/`:

- `i3322_selftest.pdf`, `i3322_selftest.tex`, `fig_chain.pdf`, `fig_loss.pdf`: the paper, its LaTeX source and its figures
- `anc/critical.json`: the data for Lemma 9 and for the interval that contains I\*
- `anc/check_critical.py`, `anc/check_unique.py`: the programs of the proofs
- `anc/check_rate.py`, `anc/rate.json`: digits of the constants with proved error bounds; only the numbers in Corollary 2 use them
- the other programs in `anc/`: generators of the data, tables and figures; they are not part of the proofs

`SHA256SUMS.txt` has the digests of all these files. `README.txt` in each folder `anc` lists the programs with their commands.

## Running the checks

The checks need Python 3 and its standard library only. They were run with Python 3.12 and 3.14 on Windows.

From the folder `anc`:

| Command | Expected output |
|---|---|
| `python verify_upper_cert.py upper_bound_d3.json` | `VERIFIED` (Lemma 7) |
| `python verify_strategy.py lower_bound_strategy_d3.json` | `VERIFIED: I3322 = 1/4` |
| `python verify_strategy.py lower_bound_strategy_d2.json` | `VERIFIED: I3322 = 1/4` |
| `python verify_chain_cert.py chains_n11.json` | `VERIFIED` (Lemma 12) |
| `python verify_strategy.py lower_bound_strategy_d12.json` | `VERIFIED: I3322 > 1/4 + 3/50000` |
| `python verify_strategy.py lower_bound_strategy_d13.json` | `VERIFIED: I3322 > 1/4 + 1/5000` |
| `python verify_strategy.py lower_bound_strategy_d30.json` | `VERIFIED: I3322 > 1/4 + 1/25000` |
| `python two_angle_witness.py` | `Phi > 5/4: True` |
| `python verify_gap_theorem.py lower_bound_strategy_d12.json lower_bound_strategy_d30.json` | `VERIFIED` (algebra of Theorem 13) |
| `python verify_gap_theorem.py --selftest` | `SELFTEST PASSED` |
| `python verify_labels.py label_weights.json` | `VERIFIED` (Theorem 15 and Proposition 16) |
| `python verify_labels_second.py label_weights.json` | `VERIFIED` (the same) |
| `python verify_five_pairs.py five_pairs.json --jobs 3` | `VERIFIED` (Lemma 31) |
| `python verify_five_pairs_second.py five_pairs.json --jobs 3` | `VERIFIED` (the same) |
| `python verify_families.py families.json --jobs 3` | `VERIFIED` (Lemma 37) |
| `python verify_families_second.py families.json --jobs 3` | `VERIFIED` (the same) |
| `python verify_contact.py contact_family.json` | `VERIFIED` (Lemmas 32 and 40) |
| `python verify_contact_second.py contact_family.json` | `VERIFIED` (the same) |

From the folder `self-testing/anc`:

| Command | Expected output |
|---|---|
| `python check_critical.py` | `VERIFIED` (interval for I\*, Lemma 9, Table 3) |
| `python check_unique.py` | `VERIFIED` (Section 7: there is only one orbit) |
| `python check_rate.py` | `VERIFIED` (digits of the constants of Theorem 1) |

Each command ends with exit code 0. On a laptop the four with `--jobs` take one to three minutes each, the others less than half a minute.

The SHA-256 digests of the five certificates and of the weights for Theorem 15, also printed in the first paper, are

    71df1e3f11852f67a3266198b3c356d4d02dab358dc38173ebd0b33087969fdd  upper_bound_d3.json
    d2bedc4a36fd57b2544576a5b5a25d3be85ee4107fcd247eb7968e1daf9b08e8  chains_n11.json
    0f19fdeecb1de687e0ae87cff54ccae433dedcafea929f40a38781984d71cb9c  five_pairs.json
    15c6d3dbe66e9ade4c41fb226751b17322cf3dbecfcea61800f283ae9784798d  families.json
    5021de1b782833386047c852383f697df761300dd772d01bb1ec8272246f9efb  contact_family.json
    573904858b77b8a952fc882c53d8c78be55eb0b1135188b4078c778c1c46d969  label_weights.json

## Building the PDF

Run `pdflatex beta3_i3322_v8` three times in the main folder, and `pdflatex i3322_selftest` three times in `self-testing`.

## Use of AI

The author wrote the research brief and directed the research. Anthropic Claude was the tool for exploring the problem, developing the proofs and the programs, searching the literature, comparing the citations with their sources and drafting the text. The tool is not an author. The author checked by hand all the arguments of the first paper, ran the verifiers of the five certificates, of the strategies, of the algebra of Theorem 13 and of the numbers of Theorem 15, and takes responsibility for the research, text, proofs and code.

## Licence

[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0).
