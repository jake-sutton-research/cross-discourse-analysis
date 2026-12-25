# Cross-Discourse Analysis: Representations of AI in Public and Institutional Discourse

A computational discourse-analysis pipeline investigating how artificial intelligence is represented across public online discussion and institutional communication. The project combines web-based document collection, Reddit comment extraction, sentence-based corpus construction, AI-assisted discourse annotation, and statistical analysis to examine differences in anthropomorphism, agency, and responsibility.

## Overview

This project investigates how artificial intelligence is discussed across two forms of discourse:

- **Public discourse:** Discussions and opinions expressed by users on Reddit.
- **Institutional discourse:** Documents published by governments, international organisations, regulatory institutions, and AI companies.

The project constructs a comparative corpus from these sources and examines how AI is represented in relation to three conceptual dimensions:

1. **Anthropomorphism:** Whether AI systems are described using human-like characteristics, qualities, or social roles.
2. **Agency:** How the capacity to act, make decisions, and exercise autonomy is attributed to AI systems and other actors.
3. **Responsibility:** How accountability for AI-related actions, decisions, and consequences is attributed to humans, institutions, corporations, AI systems, or combinations of these actors.

The project preserves information about the origins of each text, making it possible to compare how different communicative environments frame AI, its capabilities, its relationship with human actors, and the allocation of responsibility.

The analytical workflow uses AI-assisted annotation to identify relevant representations within individual Reddit comments and institutional text segments. These annotations are examined through descriptive statistics, cross-source comparisons, and supplementary sensitivity analyses.

## Research Question

How do representations of artificial intelligence differ between public and institutional discourse in relation to anthropomorphism, agency, and responsibility?

The project investigates three related questions:

- **Anthropomorphism:** Do public discussions and institutional documents differ in the extent to which AI is represented as possessing human-like cognitive, emotional, intentional, or social characteristics?
- **Agency:** How do the two discourse environments represent human-directed, delegated, collaborative, autonomous, and distributed forms of AI-related agency?
- **Responsibility:** How is accountability for AI-related actions and consequences attributed across human, institutional, corporate, AI, and shared actors?

The broader objective is to examine whether differences in communicative context correspond to differences in how AI is conceptualised and positioned within social and institutional relationships.

## System Architecture

The system consists of six principal stages:

1. Institutional document collection.
2. Public discourse collection.
3. Master corpus construction using sentence-based, length-controlled institutional chunks.
4. AI-assisted discourse annotation.
5. Main statistical analysis and results generation.
6. Supplementary comparative and sensitivity analyses.

### Research pipeline

```text
          INSTITUTIONAL DISCOURSE
                     |
                     v
          01_institutional_scraper.py
                     |
                     v
              institutional_data/
                     |
                     |
                     |              PUBLIC DISCOURSE
                     |                     |
                     |                     v
                     |             02_public_scraper.py
                     |                     |
                     |                     v
                     |                public_data/
                     |                     |
                     +----------+----------+
                                |
                                v
                       03_build_master_corpus.py
                                |
                                v
                         processed_data/
                         /      |       \
                        v       v        v
                  master_corpus.csv   corpus_audit.json
                        |
                        v
                    04_ai_annotator.py
                        |
                        v
                     annotation/
                        |
                        v
                   annotations.csv
                        |
                        v
                   05_thesis_results.py
                        |
                        v
                      results/
                        |
                        v
              06_supplementary_analysis.py
                        |
                        v
             results/supplementary/
```

## 1. Institutional Discourse Collection

**Implementation:** `01_institutional_scraper.py`

The first collection stage retrieves publicly available institutional documents relating to artificial intelligence.

The scraper uses search queries to identify relevant material from predefined institutional sources.

These include:

| Source category | Organisations |
|---|---|
| Government | UK Government, US Government |
| European institutions | European Commission, European Union |
| International organisations | OECD, UNESCO, United Nations |
| AI companies | OpenAI, Google DeepMind, Anthropic, Microsoft AI, Meta AI |

The search strategy targets several overlapping areas of AI discourse:

- Artificial intelligence, agency and autonomy.
- Human oversight and accountability.
- Anthropomorphism and personhood.
- AI governance, regulation and policy.
- AI safety, risk and transparency.
- Social impact and responsibility.
- AI agents and decision-making.
- Trust and human–AI interaction.

### Collection process

The institutional scraper:

- Searches predefined institutional domains for relevant documents.
- Identifies candidate documents and retrieves their content.
- Extracts text from HTML pages and PDF documents.
- Preserves document metadata, including titles, publication dates, authors, organisations and URLs.
- Filters documents according to publication date and word count.
- Removes duplicate URLs.
- Records collection activity in a structured manifest.

The collection is restricted to documents published within the preceding 365 days, subject to the scraper's configured date and content filters.

The default word-count thresholds are 100 and 30,000 words.

Collected documents are saved in `institutional_data/`, with structured metadata recorded in `institutional_manifest.jsonl`.

## 2. Public Discourse Collection

**Implementation:** `02_public_scraper.py`

The second collection stage retrieves publicly available Reddit discussions relating to artificial intelligence.

Reddit provides a different communicative environment from institutional publications. Its discussions include informal language, personal experiences, opinions, speculative claims, interpersonal exchanges, and direct evaluations of AI technologies.

The scraper uses Playwright to interact with Reddit's web interface, retrieve posts, expand comment threads, and extract individual comments.

### Target communities

The configured subreddit collection includes:

- OpenAI
- ClaudeAI
- GeminiAI
- DeepSeek
- AIethics
- AIAlignment
- aisafety
- ControlProblem
- CharacterAI
- replika
- SillyTavernAI
- KindroidAI
- MachineLearning
- LocalLLaMA
- LocalLLM
- LLMDevs
- AI_Agents
- StableDiffusion
- Midjourney
- aiArt
- WritingWithAI

### Collection process

The scraper:

- Navigates the configured subreddits.
- Retrieves top posts of the year.
- Expands comment threads to expose additional discussion.
- Extracts comment text and associated metadata.
- Records comment identifiers, authors, dates, subreddit names and source URLs.
- Removes duplicate comment identifiers.
- Filters comments according to configured word-count thresholds.

The configured comment-length range is **35–225 words**.

Comments are saved individually in `public_data/`, organised by subreddit.

The scraper also maintains a collection log and a persistent browser profile.

## 3. Master Corpus Construction

**Implementation:** `03_build_master_corpus.py`

The third stage combines the two independently collected datasets into a unified research corpus.

The revised corpus construction process is designed to produce more comparable analytical units across public and institutional discourse.

Previously, institutional documents were divided into individual paragraphs, while Reddit comments were retained as complete units. This meant that the resulting analytical units could differ substantially in length and structure.

The revised implementation addresses this problem through sentence-based chunking of institutional documents.

The objective is to bring institutional analytical units into a defined word-count range while preserving sentence boundaries, contextual information, and the provenance of each observation.

### 3.1 Public discourse: complete Reddit comments

Each Reddit comment is retained as one complete analytical unit.

Comments are not further segmented by the corpus builder.

This preserves the original communicative contribution, including its linguistic structure, rhetorical continuity, and immediate conversational meaning.

Public comments retain the word-count restrictions applied during collection, which are configured at 35–225 words.

### 3.2 Institutional discourse: sentence-based chunking

Institutional documents are processed using spaCy sentence-boundary detection.

Rather than treating every paragraph as an independent analytical observation, the corpus builder groups consecutive sentences into chunks targeting:

| Parameter | Word count |
|---|---:|
| Minimum target | 35 |
| Maximum target | 225 |

The resulting units are intended to be more comparable in length to the Reddit comments.

The chunking process operates according to several rules:

**Sentence preservation**

Institutional text is segmented using spaCy's trained dependency parser (`en_core_web_sm`).

Complete sentences are combined to form analytical chunks. Sentences are not deliberately split simply to satisfy a word-count threshold.

**Maximum chunk length**

A new chunk is started when adding the next complete sentence would exceed 225 words.

**Minimum chunk length**

The builder attempts to produce chunks containing at least 35 words.

Where a final remainder is shorter than 35 words, it is merged into the preceding chunk when the combined length does not exceed 225 words.

Where merging would exceed the maximum, the shorter remainder is retained and flagged in the corpus audit.

**Oversized sentences**

An individual sentence exceeding 225 words is retained intact rather than divided. Such units are flagged for inspection.

**Headings and bullet points**

Explicit structural elements, including Markdown headings, bullet points, numbered lists, short uppercase headings and recognised standalone headings, are retained as separate text segments during preparation.

They are subsequently processed and incorporated into the sentence-based chunking procedure.

**Whitespace and line wrapping**

Normal line wrapping, tabs and consecutive newline characters are normalised as whitespace rather than automatically interpreted as paragraph boundaries.

This prevents arbitrary formatting differences between documents from producing unnecessary analytical units.

**Text preservation**

The procedure is designed to preserve complete sentences and source text, including final fragments without terminal punctuation.

The 35-word minimum is therefore a target rather than an absolute constraint. Some shorter or longer units may remain where sentence boundaries or the source itself make further adjustment inappropriate.

### 3.3 Processing and optimisation

The corpus builder uses batch processing through spaCy's `nlp.pipe()` functionality.

The model is loaded once and institutional text segments are processed in batches, with a configured batch size of 64.

This improves processing efficiency when constructing the corpus from larger collections of institutional documents.

The builder also:

- Reads institutional and public collection outputs.
- Extracts source metadata and document text.
- Preserves Reddit comments as complete units.
- Constructs sentence-based institutional chunks.
- Preserves document identifiers and source information.
- Records each unit's position within its original document.
- Generates deterministic identifiers for analytical units.
- Removes duplicate units.
- Retains contextual information before and after institutional chunks.
- Combines the records into one unified dataset.

### 3.4 Corpus outputs

The resulting corpus is exported in three files:

| Output | Description |
|---|---|
| `master_corpus.csv` | Structured tabular corpus used by subsequent analytical stages |
| `master_corpus.jsonl` | Line-delimited JSON representation of the corpus |
| `corpus_audit.json` | Processing configuration, corpus statistics and integrity checks |

All three files are saved in `processed_data/`.

### 3.5 Corpus audit

The new corpus audit provides a record of the construction process and allows the resulting analytical units to be inspected.

It records:

- Processing configuration and target chunk lengths.
- spaCy model and version.
- Batch-processing configuration.
- Total analytical units.
- Number of Reddit comments.
- Number of institutional chunks.
- Number of unique documents and source files.
- Average, minimum and maximum institutional chunk lengths.
- Chunks falling below the minimum target.
- Chunks exceeding the maximum target.
- Duplicate analytical identifiers.
- Empty analytical units.
- Missing metadata.
- Contextual continuity checks.
- Unit-index integrity.

The audit also records the handling of oversized sentences, short remainders, and source-specific segmentation.

This provides transparency about the actual distribution of analytical unit lengths rather than assuming that all units fall within the intended range.

### 3.6 Corpus metadata

The unified corpus preserves fields including:

- `unit_id`
- `document_id`
- `source_type`
- `platform`
- `subreddit`
- `organisation`
- `source_category`
- `document_type`
- `title`
- `author`
- `published_date`
- `collected_at`
- `url`
- `unit_type`
- `unit_index`
- `word_count`
- `context_before`
- `text`
- `context_after`
- `source_file`

This structure allows subsequent analyses to distinguish between source types while retaining the contextual information necessary for interpreting individual observations.

## 4. AI-Assisted Discourse Annotation

**Implementation:** `04_ai_annotator.py`

The fourth stage applies an AI-assisted annotation framework to the master corpus.

Using the OpenAI Responses API, the system examines individual analytical units and identifies representations associated with anthropomorphism, agency, and responsibility.

The annotation process uses 15 binary research labels, organised into three conceptual dimensions.

Each analytical unit can receive multiple labels, allowing different representations to coexist within the same passage.

### Dimension 1: Anthropomorphism

| Label | Description |
|---|---|
| `anthro_cognitive` | AI is attributed human-like understanding, knowledge, reasoning, learning or memory. |
| `anthro_emotional` | AI is attributed feelings or emotional experience. |
| `anthro_intentional` | AI is represented as possessing its own intentions, plans or motivations. |
| `anthro_social` | AI is positioned through human-like social roles or relationships. |

### Dimension 2: Agency

| Label | Description |
|---|---|
| `agency_human_directed` | AI acts under explicit human instruction, supervision or control. |
| `agency_delegated` | A person or organisation delegates a task or decision to AI. |
| `agency_collaborative` | Humans and AI jointly contribute to an activity or outcome. |
| `agency_autonomous` | AI is represented as independently initiating or determining actions. |
| `agency_distributed` | Agency is distributed across human, institutional and technological actors. |

### Dimension 3: Responsibility

| Label | Description |
|---|---|
| `responsibility_human` | An individual human is held accountable. |
| `responsibility_institutional` | A public or other institution is held accountable. |
| `responsibility_corporate` | A private company or commercial provider is held accountable. |
| `responsibility_ai` | AI itself is explicitly represented as accountable or blameworthy. |
| `responsibility_shared` | Accountability is explicitly shared between multiple actors. |
| `responsibility_unspecified` | Responsibility is discussed without identifying the accountable actor. |

### Annotation outputs

The annotation system produces structured records containing:

- Original corpus metadata.
- The 15 binary annotation labels.
- Dimension-level explanatory rationales.
- Supporting evidence.
- Confidence information.
- An indication of whether human review is required.
- Human-review status and correction fields.

The system also supports concurrent annotation requests, retry handling, and the identification of previously annotated records.

Principal outputs:

| File | Description |
|---|---|
| `annotations.csv` | Structured annotation dataset |
| `annotations.jsonl` | JSONL annotation dataset |
| `failed_records.jsonl` | Records that could not be successfully processed |

These files are saved in `annotation/`.

### Human review

AI-generated annotations should be treated as provisional research outputs rather than independently validated classifications.

The annotation framework includes fields for human review and correction. These provide a mechanism for checking classifications, evaluating ambiguous cases, and documenting disagreements between model-generated annotations and human interpretation.

Human validation is particularly important where representations of agency, intentionality and responsibility involve implicit meanings or ambiguous linguistic constructions.

## 5. Main Statistical Analysis and Results Generation

**Implementation:** `05_thesis_results.py`

The fifth stage analyses the annotated corpus and generates the principal comparative results.

The analysis examines how frequently the 15 research labels occur in public and institutional discourse.

The script groups the labels into their three conceptual dimensions and compares their distributions across the two source categories.

### Principal analytical outputs

**1. Label prevalence**

Calculates the number and proportion of analytical units containing each label, separately for public and institutional discourse.

**2. Dimension prevalence**

Calculates the proportion of analytical units containing at least one label within each conceptual dimension:

- Anthropomorphism.
- Agency.
- Responsibility.

**3. Cross-source comparisons**

Compares the prevalence of individual labels between the two discourse environments.

**4. Statistical testing**

The analysis uses:

- Chi-square tests of independence.
- Fisher's exact tests where expected cell frequencies are small.
- Cramér's V as a measure of association.
- Benjamini–Hochberg false-discovery-rate correction across the 15 label comparisons.

These are exploratory comparisons and do not independently account for all forms of clustering between analytical units.

**5. Co-occurrence analysis**

Examines the extent to which different annotation labels occur together within the same analytical unit.

**6. Subgroup analysis**

Where sufficient observations are available, the script generates summaries for individual subreddits and institutional organisations.

**7. Visualisation**

The script generates graphical representations of the comparative results using Matplotlib, including label prevalence, dimension prevalence, co-occurrence and prevalence differences.

Where sufficient dated observations are available, it also generates monthly prevalence summaries.

### Results structure

The principal analysis generates:

```text
results/
│
├── tables/
│   ├── 01_label_prevalence_by_source.csv
│   ├── 02_dimension_prevalence_by_source.csv
│   ├── 03_source_comparison_tests.csv
│   ├── 04_label_cooccurrence_counts.csv
│   ├── 05_public_subreddit_summary.csv
│   ├── 06_institutional_organisation_summary.csv
│   └── 07_monthly_label_trends.csv
│
├── figures/
│   └── [generated PNG figures]
│
├── analysis_audit.json
│
└── results_summary.txt
```

Some subgroup and monthly outputs are conditional on the availability of suitable observations.

The audit file records the number of input and included observations, source-level counts, label fields used, and methodological qualifications.

The text summary provides an automatically generated descriptive overview of the findings.

These outputs support further interpretation and incorporation into the associated research thesis.

## 6. Supplementary Comparative and Sensitivity Analyses

**Implementation:** `06_supplementary_analysis.py`

The sixth stage introduces supplementary analyses designed to extend the principal findings and investigate whether observed differences between public and institutional discourse are robust to alternative comparisons.

Whereas `05_thesis_results.py` primarily compares the two broad source categories, the supplementary analysis introduces three-way comparisons, cluster-aware resampling, length-matched comparisons and word-normalised prevalence measures.

The script reads:

- `annotation/annotations.csv`
- `processed_data/master_corpus.csv`

It joins the annotation data to the master corpus using `unit_id`, allowing analytical labels to be examined alongside the original word counts.

All four supplementary outputs are saved to `results/supplementary/`.

### 6.1 Three-way prevalence comparison

The first analysis distinguishes between three source groupings:

1. Public Reddit discourse.
2. AI companies.
3. Non-company institutional sources, operationalised in the script as the `public_sector` category.

This allows the analysis to investigate whether differences between public and institutional discourse conceal variation between commercial AI organisations and other institutional sources.

The script calculates the prevalence of all 15 labels and the three derived dimension-level indicators:

- `anthropomorphism_any`
- `agency_any`
- `responsibility_any`

It also reports the number of analytical units and clusters in each group.

**Output:**

`three_way_prevalence.csv`

### 6.2 Cluster bootstrap analysis

The second analysis estimates the difference in prevalence between public and institutional discourse using cluster bootstrap resampling.

This addresses an important methodological issue: analytical units originating from the same discussion thread or institutional document should not automatically be treated as entirely independent observations.

The cluster definitions are:

| Source | Cluster definition |
|---|---|
| Public Reddit discourse | Reddit thread identifier extracted from the comment URL |
| Institutional discourse | Original document identifier (`document_id`) |

The script performs **2,000 bootstrap resamples**.

For each resample, clusters are sampled with replacement within each source category. Prevalence is calculated from the aggregated positive labels and analytical-unit counts.

The resulting public-minus-institutional differences are reported in percentage points.

The output includes:

- Observed prevalence differences.
- Lower 95% bootstrap interval.
- Upper 95% bootstrap interval.
- An indicator of whether the interval excludes zero.

A fixed random seed (`20261225`) is used to support reproducibility.

**Output:**

`cluster_bootstrap_differences.csv`

### 6.3 Length-matched comparison

The third analysis provides a sensitivity check for differences that may arise from variations in analytical unit length.

Although the revised master corpus targets 35–225-word institutional chunks and the Reddit collector uses a corresponding 35–225-word range, the two distributions are not identical.

This analysis therefore restricts the comparison to analytical units containing between **100 and 225 words inclusive**.

The script recalculates label and dimension prevalence for public and institutional discourse within this restricted subset.

The purpose is to investigate whether the observed differences persist when shorter units are excluded and a more directly comparable length range is used.

**Output:**

`length_matched_100_225.csv`

### 6.4 Word-normalised prevalence

The fourth analysis calculates the prevalence of research labels relative to the total number of words in each source category.

Rather than relying exclusively on the proportion of analytical units containing a particular label, this measure calculates the number of label-positive observations per 1,000 corpus words.

This offers an additional denominator-based perspective on differences between public and institutional discourse.

**Output:**

`labels_per_1000_words.csv`

### Supplementary output structure

The complete output directory is:

```text
results/
│
└── supplementary/
    │
    ├── three_way_prevalence.csv
    │
    ├── cluster_bootstrap_differences.csv
    │
    ├── length_matched_100_225.csv
    │
    └── labels_per_1000_words.csv
```

### Interpretation

These supplementary analyses provide complementary checks on the main comparative results.

The three-way analysis distinguishes between different institutional source categories.

The cluster bootstrap accounts for the specified clustering structure when estimating prevalence differences and intervals.

The length-matched analysis examines whether comparisons persist within a restricted range of analytical unit lengths.

The per-1,000-word analysis provides an alternative normalisation of label prevalence.

None of these procedures independently eliminates all potential sampling bias, source differences or annotation uncertainty. Their results should therefore be interpreted alongside the principal analysis and the methodological limitations discussed below.

## Technical Implementation

The project combines web scraping, browser automation, corpus processing, structured language-model annotation and statistical analysis.

| Component | Technology | Purpose |
|---|---|---|
| Institutional collection | Requests, BeautifulSoup, Trafilatura, PyMuPDF | Retrieval and extraction of institutional documents |
| Search | DuckDuckGo Search (`ddgs`) | Identification of relevant documents |
| Public collection | Playwright | Reddit browser automation and comment extraction |
| Corpus construction | Python, spaCy, CSV, JSON | Sentence detection, chunk construction, metadata preservation and corpus integration |
| AI annotation | OpenAI Python SDK | Structured classification using the Responses API |
| Statistical analysis | Pandas, NumPy, SciPy | Comparative statistics and sensitivity analyses |
| Visualisation | Matplotlib | Generation of analytical figures |

The project is organised into six independent scripts, allowing collection, preprocessing, annotation, primary analysis and supplementary analysis to be performed as separate stages.

## Repository Structure

```text
cross-discourse-analysis/
│
├── annotation/
│   ├── annotations.csv
│   ├── annotations.jsonl
│   └── failed_records.jsonl
│
├── institutional_data/
│
├── processed_data/
│   ├── master_corpus.csv
│   ├── master_corpus.jsonl
│   └── corpus_audit.json
│
├── public_data/
│
├── results/
│   ├── tables/
│   ├── figures/
│   ├── supplementary/
│   ├── analysis_audit.json
│   └── results_summary.txt
│
├── 01_institutional_scraper.py
│
├── 02_public_scraper.py
│
├── 03_build_master_corpus.py
│
├── 04_ai_annotator.py
│
├── 05_thesis_results.py
│
├── 06_supplementary_analysis.py
│
└── README.md
```

The data directories contain the outputs of the corresponding collection and analytical stages.

## Running the Project

### Requirements

Python and the dependencies used by the six scripts are required.

Install the dependencies with:

```bash
pip install requests trafilatura pymupdf beautifulsoup4 ddgs playwright openai pandas numpy scipy matplotlib spacy
```

Download the spaCy English language model:

```bash
python -m spacy download en_core_web_sm
```

Install the Playwright Chromium browser:

```bash
playwright install chromium
```

The annotation stage requires an OpenAI API key.

Set the appropriate environment variable before running the annotation script:

```bash
export OPENAI_API_KEY="your-api-key"
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="your-api-key"
```

### Execution sequence

Run the scripts from the repository root.

**Step 1 — Collect institutional documents**

```bash
python 01_institutional_scraper.py
```

Collects documents from the configured institutional sources and saves them in `institutional_data/`.

**Step 2 — Collect public discourse**

```bash
python 02_public_scraper.py
```

Collects Reddit comments from the configured subreddits and saves them in `public_data/`.

The browser collector uses a persistent browser profile and is configured to run with a visible browser.

**Step 3 — Construct the master corpus**

```bash
python 03_build_master_corpus.py
```

Combines the collected documents and comments into a unified corpus.

Reddit comments are retained as complete units, while institutional documents are processed into sentence-based chunks targeting 35–225 words.

The script generates:

- `processed_data/master_corpus.csv`
- `processed_data/master_corpus.jsonl`
- `processed_data/corpus_audit.json`

Optional arguments allow the input and output directories to be specified:

```bash
python 03_build_master_corpus.py \
    --public-dir public_data \
    --institutional-dir institutional_data \
    --output-dir processed_data
```

**Step 4 — Annotate the corpus**

```bash
python 04_ai_annotator.py
```

Processes the master corpus using the OpenAI API.

The script supports configurable input, output directory, model, processing limit, retry count and concurrency.

For example:

```bash
python 04_ai_annotator.py \
    --input processed_data/master_corpus.csv \
    --output-dir annotation \
    --limit 100 \
    --workers 8
```

A limit of zero processes all pending records.

**Step 5 — Generate main comparative results**

```bash
python 05_thesis_results.py
```

Analyses the annotation dataset and generates tables, figures, an audit file and a descriptive results summary.

Optional arguments:

```bash
python 05_thesis_results.py \
    --input annotation/annotations.csv \
    --output-dir results \
    --min-group-n 5
```

**Step 6 — Run supplementary analyses**

```bash
python 06_supplementary_analysis.py
```

Runs the four supplementary analyses:

- Three-way prevalence comparison.
- Cluster bootstrap differences.
- Length-matched comparison (100–225 words).
- Label prevalence per 1,000 words.

Outputs are saved in:

```text
results/supplementary/
```

An optional positional argument specifies the project root:

```bash
python 06_supplementary_analysis.py /path/to/cross-discourse-analysis
```

The supplementary script requires both the master corpus and annotation CSV, so Steps 3 and 4 must already have been completed.

The stages should be executed in sequence because each depends on outputs generated by preceding stages.

## Research Methodology and Limitations

The project provides an integrated computational framework for comparing public and institutional discourse. Several methodological considerations remain important when interpreting its results.

### Sampling and representativeness

The collected material represents a selected sample of online discussions and institutional publications.

The configured Reddit communities and institutional domains do not constitute a representative sample of all public or institutional discourse about artificial intelligence.

The results should therefore be interpreted as describing the collected corpus rather than establishing population-wide patterns.

### Differences in source structure and analytical unit length

Reddit comments and institutional documents differ in length, communicative purpose, authorship, context and rhetorical conventions.

The revised corpus construction procedure improves comparability by retaining complete Reddit comments while grouping institutional text into sentence-based chunks targeting 35–225 words.

However, the procedures are not identical.

Reddit comments retain their original comment boundaries, whereas institutional chunks are constructed from complete sentences. The length distributions may therefore still differ, and some institutional units may fall outside the target range where sentence preservation requires it.

The supplementary length-matched analysis restricts comparisons to units of 100–225 words, providing an additional sensitivity check. It does not eliminate all differences in source structure or sampling.

### Annotation validity

The 15 research labels are generated using an AI-assisted classification process.

Although the annotation system produces structured labels, explanatory rationales and confidence information, these outputs do not independently establish classification accuracy.

Human review and systematic validation are necessary to establish the reliability of the annotations.

### Contextual interpretation

The interpretation of anthropomorphism, agency and responsibility can depend on context.

For example, references to an AI system making a decision do not necessarily imply that it possesses autonomous agency. Similarly, attributing an action to an AI system does not automatically establish that the system is considered morally or legally responsible.

The annotation framework attempts to distinguish these concepts, but ambiguous cases remain an important consideration.

### Statistical dependence

Individual chunks within the same institutional document are not necessarily independent observations. Similarly, Reddit comments may be related through shared discussion threads and sources.

The main statistical comparisons use analytical units and exploratory tests.

The supplementary cluster bootstrap introduces resampling at the Reddit-thread and institutional-document levels. This provides a more appropriate treatment of the specified within-source dependencies when estimating prevalence differences.

However, the validity of the procedure depends on the completeness and accuracy of the cluster identifiers. It also does not correct for every potential sampling imbalance or source-level dependency.

The cluster bootstrap should therefore be interpreted as an additional sensitivity analysis rather than a definitive solution to statistical dependence.

### Length-related interpretation

The different segmentation procedures may influence the number of opportunities for an annotation to appear within an analytical unit.

The length-matched comparison and the per-1,000-word analysis provide alternative ways of examining this issue.

These measures should be considered alongside unit-level prevalence rather than replacing it, as each captures a different aspect of the data.

### Causal interpretation

Differences between public and institutional discourse cannot automatically be attributed to the nature of the source itself.

The analysis is observational and does not establish causal relationships between communicative context and particular representations of AI.

### Future research

Further development could include:

- Independent human annotation and inter-annotator reliability testing.
- Evaluation of AI annotation accuracy against adjudicated human labels.
- More sophisticated multilevel and cluster-aware statistical models.
- More systematic and balanced sampling across source categories.
- Temporal analysis of changing representations of AI.
- Examination of interactions between anthropomorphism, agency and responsibility.
- Qualitative analysis of representative passages.
- Investigation of differences between individual institutional categories and public communities.
- Further evaluation of unit-length matching and segmentation sensitivity.

## Project Significance

This project explores how computational methods can be used to investigate differences in the representation of artificial intelligence across distinct communicative environments.

Its principal contribution is the integration of two contrasting discourse sources within a common analytical framework.

By combining institutional document collection, public discussion extraction, sentence-based corpus construction, structured AI-assisted annotation, primary statistical comparison and supplementary sensitivity analyses, the project provides a practical approach to examining how AI is conceptualised and positioned within contemporary discourse.

The revised corpus construction methodology seeks to improve comparability between public and institutional analytical units while preserving sentence integrity and source context.

The supplementary analyses extend this framework by examining institutional subgroups, accounting for clustering in resampling, restricting comparisons to a common unit-length range, and normalising label prevalence by corpus word count.

Together, these procedures provide a more transparent and methodologically developed basis for investigating how AI is represented, how agency is attributed, and how responsibility is distributed across public and institutional discourse.

## Author

Jake Sutton

NLP | Computational Linguistics | Digital Humanities
