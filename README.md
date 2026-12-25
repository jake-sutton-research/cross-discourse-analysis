

# Cross-Discourse Analysis: Representations of AI in Public and Institutional Discourse

A computational discourse-analysis pipeline designed to investigate how artificial intelligence is represented across public online discussion and institutional communication. The project combines web-based document collection, Reddit comment extraction, paragraph-level corpus construction, AI-assisted qualitative annotation, and statistical comparison to examine differences in anthropomorphism, agency, and responsibility.

## Overview

This project investigates how artificial intelligence is discussed across two different forms of discourse:

- **Public discourse:** Discussions and opinions expressed by users on Reddit.
- **Institutional discourse:** Documents published by governments, international organisations, regulatory institutions, and AI companies.

The project constructs a comparative corpus from these sources and examines how AI is represented in relation to three conceptual dimensions:

1. **Anthropomorphism:** Whether AI systems are described using human-like characteristics, qualities, or social roles.
2. **Agency:** How the capacity to act, make decisions, and exercise autonomy is attributed to AI systems and other actors.
3. **Responsibility:** How accountability for AI-related actions, decisions, and consequences is attributed to humans, institutions, corporations, AI systems, or combinations of these actors.

Rather than treating public and institutional discourse as interchangeable, the project preserves information about the origins of each text. This makes it possible to compare how different communicative environments frame AI, its capabilities, its relationship with human actors, and the allocation of responsibility.

The system uses an AI-assisted annotation process to identify relevant representations in individual paragraphs and Reddit comments. The resulting annotations are analysed using descriptive statistics, cross-source comparisons, and exploratory statistical tests.

## Research Question

How do representations of artificial intelligence differ between public and institutional discourse in relation to anthropomorphism, agency, and responsibility?

The project investigates three related questions:

- **Anthropomorphism:** Do public discussions and institutional documents differ in the extent to which AI is represented as possessing human-like cognitive, emotional, intentional, or social characteristics?
- **Agency:** How do the two discourse environments represent human-directed, delegated, collaborative, autonomous, and distributed forms of AI-related agency?
- **Responsibility:** How is accountability for AI-related actions and consequences attributed across human, institutional, corporate, AI, and shared actors?

The broader objective is to examine whether differences in communicative context correspond to differences in how AI is conceptualised and positioned within social and institutional relationships.

## System Architecture

The system consists of five principal stages:

1. Institutional document collection.
2. Public discourse collection.
3. Master corpus construction.
4. AI-assisted discourse annotation.
5. Statistical analysis and results generation.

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
                                |
                                v
                          master_corpus.csv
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
                          /      |      \
                         v       v       v
                       Tables  Figures  Reports
```

## 1. Institutional Discourse Collection

**Implementation:** `01_institutional_scraper.py`

The first collection stage retrieves publicly available institutional documents relating to artificial intelligence.

The scraper uses search queries to identify relevant material from a predefined set of institutional sources.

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

The configured comment-length range is 35–225 words.

Comments are saved individually in `public_data/`, organised by subreddit.

The scraper also maintains a collection log and a persistent browser profile.

## 3. Master Corpus Construction

**Implementation:** `03_build_master_corpus.py`

The third stage combines the two independently collected datasets into a unified research corpus.

The purpose of this stage is to establish a consistent analytical structure while retaining the provenance of each observation.

Reddit comments and institutional documents have different underlying structures. Consequently, the system uses different segmentation procedures for the two sources.

### Text segmentation

**Public discourse**

Each Reddit comment is retained as an individual analytical unit.

**Institutional discourse**

Institutional documents are divided into paragraphs. Consecutive newline characters are treated as paragraph boundaries.

Each resulting paragraph is retained as a separate analytical unit, with its original document metadata preserved.

### Data preparation

The corpus builder:

- Reads the institutional and public collection outputs.
- Extracts metadata and document text.
- Constructs paragraph-level analytical units.
- Preserves source information and document identifiers.
- Records the position of each unit within its original document.
- Generates stable identifiers for analytical units.
- Removes duplicate units.
- Combines the records into a unified dataset.

The resulting corpus is exported in two formats:

| Output | Description |
|---|---|
| `master_corpus.csv` | Structured tabular corpus |
| `master_corpus.jsonl` | Line-delimited JSON corpus |

Both files are saved in `processed_data/`.

### Corpus metadata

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

This structure allows subsequent analyses to distinguish between source types and retain the contextual information necessary for interpreting individual observations.

## 4. AI-Assisted Discourse Annotation

**Implementation:** `04_ai_annotator.py`

The fourth stage applies an AI-assisted annotation framework to the master corpus.

Using the OpenAI Responses API, the system examines individual analytical units and identifies representations associated with anthropomorphism, agency, and responsibility.

The annotation process uses 15 binary research labels, organised into three conceptual dimensions.

Each analytical unit can receive multiple labels, allowing different representations to coexist within the same passage.

### Dimension 1: Anthropomorphism

This dimension examines whether AI systems are represented through human-like characteristics.

| Label | Description |
|---|---|
| `anthro_cognitive` | AI is attributed human-like understanding, knowledge, reasoning, learning or memory. |
| `anthro_emotional` | AI is attributed feelings or emotional experience. |
| `anthro_intentional` | AI is represented as possessing its own intentions, plans or motivations. |
| `anthro_social` | AI is positioned through human-like social roles or relationships. |

### Dimension 2: Agency

This dimension examines how the capacity to act and exercise control is represented.

| Label | Description |
|---|---|
| `agency_human_directed` | AI acts under explicit human instruction, supervision or control. |
| `agency_delegated` | A person or organisation delegates a task or decision to AI. |
| `agency_collaborative` | Humans and AI jointly contribute to an activity or outcome. |
| `agency_autonomous` | AI is represented as independently initiating or determining actions. |
| `agency_distributed` | Agency is distributed across human, institutional and technological actors. |

### Dimension 3: Responsibility

This dimension examines how accountability is attributed.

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

- The original corpus metadata.
- The 15 binary annotation labels.
- Dimension-level explanatory rationales.
- Supporting evidence.
- Confidence information.
- An indication of whether human review is required.
- Human-review status and correction fields.

The system also supports concurrent annotation requests, retry handling, and the identification of previously annotated records.

The principal outputs are:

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

## 5. Statistical Analysis and Results Generation

**Implementation:** `05_thesis_results.py`

The final stage analyses the annotated corpus and generates comparative results.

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

**5. Visualisation**

The script generates graphical representations of the comparative results using Matplotlib.

### Results structure

The analysis generates the following outputs:

```text
results/
│
├── tables/
│   ├── 01_label_prevalence_by_source.csv
│   ├── 02_dimension_prevalence_by_source.csv
│   └── [additional comparative tables]
│
├── figures/
│   └── [generated PNG figures]
│
├── analysis_audit.json
│
└── results_summary.txt
```

The audit file records the number of input and included observations, source-level counts, label fields used, and methodological qualifications.

The text summary provides an automatically generated descriptive overview of the findings.

These outputs are intended to support further interpretation and incorporation into the associated research thesis.

## Technical Implementation

The project combines web scraping, browser automation, corpus processing, structured language-model annotation and statistical analysis.

| Component | Technology | Purpose |
|---|---|---|
| Institutional collection | Requests, BeautifulSoup, Trafilatura, PyMuPDF | Retrieval and extraction of institutional documents |
| Search | DuckDuckGo Search (`ddgs`) | Identification of relevant documents |
| Public collection | Playwright | Reddit browser automation and comment extraction |
| Corpus construction | Python, CSV, JSON | Text segmentation, metadata preservation and corpus integration |
| AI annotation | OpenAI Python SDK | Structured classification using the Responses API |
| Statistical analysis | Pandas, NumPy, SciPy | Comparative statistics and significance testing |
| Visualisation | Matplotlib | Generation of analytical figures |

The system is organised into five independent scripts, allowing collection, preprocessing, annotation and analysis to be performed as separate stages.

## Repository Structure

```text
cross-discourse-analysis/
│
├── annotation/
│
├── institutional_data/
│
├── processed_data/
│
├── public_data/
│
├── results/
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
└── README.md
```

The data directories contain the outputs of the corresponding collection and analysis stages.

## Running the Project

### Requirements

Python and the dependencies used by the five scripts are required.

Install the dependencies with:

```bash
pip install requests trafilatura pymupdf beautifulsoup4 ddgs playwright openai pandas numpy scipy matplotlib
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

Combines the collected documents and comments into a unified paragraph-level corpus.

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

**Step 5 — Generate comparative results**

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

The stages should be executed in sequence because each depends on outputs generated by the preceding stage.

## Research Methodology and Limitations

The project provides an integrated computational framework for comparing public and institutional discourse. However, several methodological considerations are important when interpreting its results.

### Sampling and representativeness

The collected material represents a selected sample of online discussions and institutional publications.

The configured Reddit communities and institutional domains do not constitute a representative sample of all public or institutional discourse about artificial intelligence.

The results should therefore be interpreted as describing the collected corpus rather than establishing population-wide patterns.

### Differences in source structure

Reddit comments and institutional documents differ in length, communicative purpose, authorship, context and rhetorical conventions.

Institutional documents are divided into paragraphs, whereas Reddit comments are treated as individual units.

Consequently, differences in annotation prevalence may partly reflect differences in source structure and segmentation.

### Annotation validity

The 15 research labels are generated using an AI-assisted classification process.

Although the annotation system produces structured labels, explanatory rationales and confidence information, these outputs do not independently establish classification accuracy.

Human review and systematic validation are necessary to establish the reliability of the annotations.

### Contextual interpretation

The interpretation of anthropomorphism, agency and responsibility can depend on context.

For example, references to an AI system making a decision do not necessarily imply that it possesses autonomous agency. Similarly, attributing an action to an AI system does not automatically establish that the system is considered morally or legally responsible.

The annotation framework attempts to distinguish these concepts, but ambiguous cases remain an important consideration.

### Statistical dependence

Individual paragraphs within the same institutional document are not necessarily independent observations. Similarly, Reddit comments may be related through shared discussion threads and sources.

The current statistical comparisons use analytical units and unadjusted exploratory tests. They do not fully account for clustering within documents or discussion threads.

More sophisticated inferential models should account for these dependencies before making stronger statistical claims.

### Causal interpretation

Differences between public and institutional discourse cannot automatically be attributed to the nature of the source itself.

The analysis is observational and does not establish causal relationships between communicative context and particular representations of AI.

### Future research

Further development could include:

- Independent human annotation and inter-annotator reliability testing.
- Evaluation of AI annotation accuracy against adjudicated human labels.
- Cluster-aware statistical models.
- More systematic and balanced sampling across source categories.
- Temporal analysis of changing representations of AI.
- Examination of interactions between anthropomorphism, agency and responsibility.
- Qualitative analysis of representative passages.
- Investigation of differences between individual institutional categories and public communities.

## Project Significance

This project explores how computational methods can be used to investigate differences in the representation of artificial intelligence across distinct communicative environments.

Its principal contribution is the integration of two contrasting discourse sources within a common analytical framework.

By combining institutional document collection, public discussion extraction, paragraph-level corpus construction, structured AI-assisted annotation and statistical comparison, the project provides a practical approach to examining how AI is conceptualised and positioned within contemporary discourse.

The distinction between anthropomorphism, agency and responsibility makes it possible to investigate not only how AI is described, but also how its capacities, relationships with human actors and accountability for consequences are represented.

The resulting framework provides a foundation for further research in computational discourse analysis, digital humanities, AI communication and the sociology of artificial intelligence.

## Author

Jake Sutton

NLP | Computational Linguistics | Digital Humanities

