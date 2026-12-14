# Quickstart: Validation Scenarios

Prerequisites: Docker with Compose; NVIDIA container toolkit for the GPU path; the dataset downloaded once into `data/raw/`; model files in `models/` (produced by Tasks 2/3 or downloaded base).

## 1. Task 1: chatbot (GPU)
1. `docker compose -f task1_chatbot/docker-compose.yml up -d`
2. Ingest: run the ingest job (see `task1_chatbot/docs`); expect 1,000 stories indexed.
3. `POST /chat {"query":"What is the story with ID 523 about?"}`: expect a grounded answer citing story 523.
4. `POST /chat {"query":"Tell me about a story with a dragon on Mars in 1850"}` (not in data): expect `grounded=false`.
5. Check the contract in [contracts/api.openapi.yaml](contracts/api.openapi.yaml).

## 2. Task 2: classifier
1. Train on the 24GB GPU using `task2_classifier/train`; runs appear in MLflow.
2. `POST /classify` with a held-out story: expect a genre and confidence.
3. Run the before/after review set and confirm the verdict counts match within the SC-004 tolerance.
4. Verify peak combined GPU memory <= 24GB (logged in MLflow).

## 3. Task 3: CPU
1. `docker compose -f task3_cpu_deploy/docker-compose.yml up -d` on a host without GPU.
2. Repeat the chat and classify calls above.
3. Run `task3_cpu_deploy/bench`: expect p50/p95 latency tables with documented conditions (threads, prompt length, warm/cold).

Expected outcomes map to SC-001 through SC-008 in [spec.md](spec.md).
