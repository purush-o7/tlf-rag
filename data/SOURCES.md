# Sources and licences

Every text in the corpus is either in the public domain or a free investor-education or regulatory document. The units in `data/processed/` are dissections that quote passages verbatim. Each one keeps its book's slug, so it can always be traced to its source.

## Public domain (raw text included in `data/raw/public-domain/`)

| Book | Author | Year | Source |
|---|---|---|---|
| The Crowd: A Study of the Popular Mind | Gustave Le Bon | 1895 | [Project Gutenberg #445](https://www.gutenberg.org/ebooks/445) |
| Extraordinary Popular Delusions and the Madness of Crowds | Charles Mackay | 1841 | [Project Gutenberg #24518](https://www.gutenberg.org/ebooks/24518) |
| Psychology of the Stock Market | G. C. Selden | 1912 | [Project Gutenberg #75570](https://www.gutenberg.org/ebooks/75570) |
| Reminiscences of a Stock Operator | Edwin Lefèvre | 1923 | [Internet Archive](https://archive.org/search?query=reminiscences+of+a+stock+operator+1923) |
| Studies in Tape Reading | Richard D. Wyckoff (as "Rollo Tape") | 1910 | [Internet Archive](https://archive.org/search?query=studies+in+tape+reading+wyckoff) |
| The Stock Market Barometer | William Peter Hamilton | 1922 | [Internet Archive](https://archive.org/search?query=stock+market+barometer+hamilton) |
| The ABC of Stock Speculation | S. A. Nelson | 1903 | [Internet Archive](https://archive.org/search?query=abc+of+stock+speculation+nelson) |

The Gutenberg texts keep the Project Gutenberg licence header. All seven works are in the public domain in the United States. Check your own jurisdiction before you redistribute them.

## Official / free: units only, PDFs not redistributed

| Document | Publisher | Year |
|---|---|---|
| Nifty & Bank Nifty Option Strategies Booklet | National Stock Exchange of India | 2024 |
| Securities Market (Investor Education Booklet) | Securities and Exchange Board of India | 2023 |
| Circular SEBI/HO/MRD/TPD-1/P/CIR/2024/132, *Measures to Strengthen Equity Index Derivatives Framework* | SEBI | 2024 |
| F&O weekly expiry rationalisation circular (NSE's implementation of the SEBI circular above) | NSE | 2024 |

SEBI and NSE publish these free on [sebi.gov.in](https://www.sebi.gov.in) and [nseindia.com](https://www.nseindia.com) for investor education. The repository **does not include the PDFs**; it includes only the dissected units, which quote short passages. To re-run ingest on these documents, download them from the publisher and save them under `data/raw/official-free/` with the filenames listed in `catalog.yaml`.

These four documents are **not** in the public domain. NSE and SEBI keep all rights in them. This project is not affiliated with or endorsed by either of them.

## Rights and removal

The excerpts from the NSE and SEBI documents are short, credited to their publisher by the unit's slug, and used only for non-commercial research and investor education. They appear in:

- the dissected units in `data/processed/`;
- the eval data in `data/eval/`, where passages are quoted to grade retrieval;
- the passage excerpts in `docs/eval_viewer.html`.

If you hold rights in any text here and want it removed, open an issue on the repository naming the document or unit. It will be taken out of the units, the index, the eval data and the viewer, and the change noted here.

## Not included

Earlier versions of this pipeline also processed copyrighted trading books. None of their text, units, embeddings or gold questions are in this repository or its history.
