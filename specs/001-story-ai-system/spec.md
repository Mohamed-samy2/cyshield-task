# Feature Specification: Story Dataset AI System

**Feature Branch**: `001-story-ai-system`

**Created**: 2026-11-30

**Status**: Draft

**Input**: User description: "Story Dataset AI System (FareedKhan/1k_stories_100_genre) per Nlp_Task.pdf: grounded story-retrieval chatbot (Task 1), 100-genre classifier that preserves chatbot quality (Task 2), and low-latency CPU deployment (Task 3), within a 24GB combined GPU memory budget."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Ask questions about any story (Priority: P1)

A user chats with an assistant that can answer questions about any of the 1,000 stories: by genre ("Tell me about stories in Science Fiction"), by ID ("What is story 523 about?"), by title ("Summarize the story titled ..."), by theme ("Find a story about adventure and friendship"), or by specific content (characters, settings, events, dialogue).

**Why this priority**: This is the core product value and the foundation Tasks 2 and 3 build on.

**Independent Test**: Run a fixed set of example queries of each type and check each answer against the source stories.

**Acceptance Scenarios**:

1. **Given** the full dataset is loaded, **When** the user asks about a story by ID, **Then** the answer describes that story and cites its ID and title.
2. **Given** a genre-level question, **When** asked, **Then** the answer lists stories that really belong to that genre.
3. **Given** a theme or content question, **When** asked, **Then** the most relevant stories are returned and details come from their text.
4. **Given** a question whose answer is not in any story or whose ID does not exist, **When** asked, **Then** the assistant says it cannot find this and does not invent content.

---

### User Story 2 - Classify a story's genre (Priority: P2)

A user submits story text and receives the predicted genre out of 100 classes, with confidence. The same underlying language model as the chatbot is used, so the chatbot is not degraded by adding this ability.

**Why this priority**: Required second capability, and its key risk is damaging Task 1.

**Independent Test**: Evaluate on a held-out test split and compare chatbot answer quality before and after classifier training.

**Acceptance Scenarios**:

1. **Given** a story text, **When** submitted, **Then** one of the 100 genres is returned with a confidence score.
2. **Given** a held-out test set, **When** evaluated, **Then** accuracy, per-class precision/recall/F1 and a confusion matrix are produced.
3. **Given** the chatbot evaluation set, **When** run before and after classifier training, **Then** quality is preserved within the agreed tolerance.

---

### User Story 3 - Fast responses on CPU only (Priority: P3)

An operator runs the chatbot and the classifier on a machine with no GPU and still gets low-latency responses.

**Why this priority**: Production deployability; depends on Stories 1 and 2 existing.

**Independent Test**: Start the system on a CPU-only host and measure response times with a documented method.

**Acceptance Scenarios**:

1. **Given** a CPU-only host, **When** the system is started with a single command, **Then** both chat and classification work.
2. **Given** the benchmark procedure, **When** executed, **Then** latency (median and tail) for chat and classification is reported with the test conditions.
3. **Given** the optimized models, **When** compared with the unoptimized ones, **Then** the accuracy and answer-quality impact is reported.

---

### User Story 4 - Reproduce and understand the work (Priority: P2)

A reviewing engineer reads the documentation, retraces data preparation, training, evaluation and deployment, and sees why each decision was made. Training runs are tracked and comparable, and the repository is organized by task.

**Why this priority**: The assessment grades reasoning and reproducibility as much as results.

**Independent Test**: A person who did not write the code follows the README and reproduces the key results.

**Acceptance Scenarios**:

1. **Given** the README, **When** followed on a fresh machine, **Then** the system builds and runs and example queries return the documented answers.
2. **Given** the repository, **When** browsed, **Then** notebooks, per-task material and data are in separate, clearly named places.
3. **Given** the training history, **When** reviewed, **Then** parameters, metrics and artifacts of every run can be inspected and compared.

### Edge Cases

- Ambiguous title matching several stories, or a mistyped title.
- A question spanning many stories ("compare all horror stories") that exceeds what fits in one answer.
- Genre names with similar meaning (genre confusion between close classes) and stories whose genre label is arguable.
- Very short, empty or very long story text submitted for classification.
- A request for a genre that does not exist in the dataset.
- Out-of-scope or adversarial questions not about the stories.
- Class imbalance or too few examples per genre (about 10 stories per genre).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST answer questions using content from all 1,000 stories of the fixed dataset.
- **FR-002**: System MUST support queries by genre, story ID, title, theme and detailed content.
- **FR-003**: Answers MUST be grounded in retrieved story text and identify the source stories (ID and title).
- **FR-004**: System MUST decline or state uncertainty when the information is not in the stories, rather than fabricate.
- **FR-005**: System MUST classify story text into one of the 100 genres and return a confidence value.
- **FR-006**: The chatbot and classifier MUST share a single language model, with classification added in a way that does not change chatbot behavior.
- **FR-007**: System MUST report accuracy, precision, recall, F1 and a confusion matrix for the classifier, including how they evolve during training.
- **FR-008**: System MUST include a repeatable before/after comparison proving chatbot quality is preserved.
- **FR-009**: Combined GPU memory use of chat and classification during Tasks 1 and 2 MUST NOT exceed 24GB.
- **FR-010**: Both capabilities MUST run on CPU only, with documented optimizations and measured latency.
- **FR-011**: System MUST be deployable with containers and start with a documented, minimal set of commands.
- **FR-012**: Training runs MUST be tracked locally with parameters, metrics and artifacts.
- **FR-013**: Repository MUST separate notebooks, task-specific material (one folder per task) and data.
- **FR-014**: Documentation MUST cover data preprocessing, training method, all hyperparameters and rationale, training duration and compute used, challenges, alternatives considered, and what would be done differently.
- **FR-015**: Documentation MUST list assumptions, the model choice with justification, deployment strategy, CPU/memory requirements, accuracy-vs-speed trade-offs and further optimization options.
- **FR-016**: Documentation MUST include example queries with responses and an architecture diagram.
- **FR-017**: The dataset MUST be used unmodified at source; only derived/preprocessed copies are allowed.

### Key Entities

- **Story**: id, title, genre, text.
- **Genre**: one of 100 labels, with the stories belonging to it.
- **Story passage**: a retrievable piece of a story linked to its Story.
- **Chat query / answer**: user question, retrieved evidence, grounded answer, cited stories.
- **Classification result**: input text, predicted genre, confidence.
- **Training run**: configuration, metrics over time, artifacts, duration and resources.
- **Evaluation report**: metrics, confusion matrix, before/after chatbot comparison, latency benchmarks.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: At least 90% of a curated chatbot test set (at least 50 questions covering all query types) is answered correctly and consistently with the source story.
- **SC-002**: 0 fabricated stories in the "not in dataset" test cases; at least 95% of those are declined correctly.
- **SC-003**: Genre classification on held-out stories reaches a documented accuracy and macro-F1 that clearly exceeds the 1% random baseline, with per-class results shown.
- **SC-004**: Chatbot quality after classifier training stays within 2 percentage points of the pre-training score on the same test set.
- **SC-005**: Peak GPU memory for chat and classification together stays at or under 24GB.
- **SC-006**: On CPU only, a typical chat question returns a first response token within 3 seconds, and genre classification returns within 2 seconds, at the median under the documented test conditions.
- **SC-007**: A new engineer reproduces the system and the key results from the README alone, in one sitting.
- **SC-008**: Every requirement in the assessment document maps to a documented answer or artifact.

## Assumptions

- Target users are assessment reviewers and engineers extending the work.
- The dataset has about 10 stories per genre, so classification uses a stratified train/validation/test split and results may be noisy; this is documented.
- Technology decisions made so far are constraints rather than requirements of this spec: Python for data work and training, Rust for the service layer, a 3B-class open language model with a single shared base and a lightweight adapter for classification, llama.cpp-style quantized inference on CPU, GPU serving via vLLM or SGLang, a local vector database, local experiment tracking, optional ONNX export, and Docker packaging. Detailed choices are settled in the plan.
- The 24GB GPU limit applies to Tasks 1 and 2; Task 3 is evaluated on CPU only.
- Latency targets in SC-006 are initial targets and can be adjusted after measuring on the actual hardware.
- Single-user/low-concurrency usage; multi-tenant scale is out of scope.
- No authentication is required; the system is run locally.
- Dataset access needs internet once, and afterward everything runs offline.
