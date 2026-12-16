# What survives a hiring subsidy?

[Read the 7-page literature review](review.pdf) · [Evidence register](evidence.csv) · [BibTeX](references.bib) · [Protocol](../experiments/employment_v03/protocol.md) · [Results and controls](../experiments/employment_v03/README.md)

## Scope and status

Targeted narrative review for the Urban Economy experiments, searched 16 December 2026. Working materials prepared with AI assistance, pending author review. No external submission or peer review. The register contains 40 distinct works, including 17 journal articles, nine conference papers, four institutional papers and ten arXiv versions. These are the versions cited, not a census of subsequent publication status. Twenty entries carry a DOI found in a publication or index record. Other entries use arXiv or an institutional or proceedings link. An absent DOI field makes no assertion that a DOI does not exist.

## How sources were selected

[Search strings](queries.txt) preserve the retrieval queries supporting the references and selected boundary searches. Web searches targeted publisher pages, proceedings, repositories and indexes including IZA, NBER, OUP, AEA, Banca d'Italia, ScienceDirect, PubMed, IEEE, DBLP, arXiv, NeurIPS, ICLR and OpenReview. Full-text literature search was also used for competing accounts of subsidy expiry. The last two queries in the log record that pass. Searches used English terms and had no lower year cutoff. Results depend on indexing and access.

Included works connect to an outcome, institutional mechanism, simulator, learning algorithm or inferential choice. Duplicate versions were merged under one key. Excluded material includes generic AI labor forecasts, unrelated LLM benchmarks and unverified summaries. The register links the records checked for each claim. Evidence was read at abstract, excerpt or relevant full-text section level depending on access. No claim that every article was read in full. This is not a PRISMA review, formal citation audit or quantitative meta-analysis. The set was selected for relevance and cannot prove that the proposed test is original. Before submission, read the full versions, check revisions and publisher metadata again, and search additional databases with the final estimand.

## Nearest precedents

| Study | Overlap | Remaining distinction |
|---|---|---|
| Ardito et al. (2025) | Separation at incentive expiry | Real subsidized open-ended jobs. Our temporary-contract renewal is a hypothetical intervention. |
| Cantarella et al. (2025) | Earlier conversion versus sustained permanent hiring | Tuscany eligibility change. Our experiment fixes the pre-branch cohort and varies renewal access. |
| Adusumilli et al. | Dynamic allocation subject to constraints | Individual assignment with trial evidence versus an aggregate synthetic controller. |
| Chen and Zhang (2025) | Learning agents in a labor market | Their decision makers are firms. Our planner controls interventions. |
| Skalse et al. (2022), Laidlaw et al. (2025) | Preference reversals and proxy rewards | No independently validated welfare reward or reference distribution in our pilots. |

## Assumption register

| Mechanism | v0.2 or extension | Empirical connection and limit |
|---|---|---|
| Common job loss | 0.015 per step | Synthetic. Gives a 12-step upper bound of about 83.41%. No time calibration. |
| Temporary expiry and conversion | 0, .10, .30 and 0, .50, 1 | Filomena and Picchio support testing heterogeneous outcomes. Neither probabilities nor weights come from their study. |
| Training | cost .024, decay .025, gain .045 | Card et al. motivate delayed evaluation. The formula can improve hiring immediately and has no training lock-in. |
| Hiring support | cost .035, hire .24 of remaining unemployed | The policy concerns new jobs. Intensity and non-proportional expenditure are arbitrary. |
| Demand | persistence .85, noise scale .09, shock −.35 | A designed stress test. No conversion to a historical recession. |
| Renewal | price .035/.24 with multipliers, potential coverage 0, .5, 1 | Expiry literature motivates a separate intervention. The price is a normalization and coverage is a scenario choice. |

## Build and verification

Run from this directory with Python 3 and TeX Live including natbib, lmodern, fancyhdr, geometry, hyperref and xcolor.

    python check.py
    latexmk -pdf -halt-on-error review.tex

The checker tests internal citation coverage and field consistency. It cannot certify external metadata or causal claims. The reusable related_work.tex uses natbib. The wrapper supplies discretionary page breaks and formatting. Include the section with the corresponding bibliography in any future manuscript.
