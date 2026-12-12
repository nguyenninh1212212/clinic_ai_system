# Healthcare AI Platform

One modular FastAPI backend serves patient and doctor clients through the same Chat, RAG, OCR/Document, and Vision services. Role-specific prompt/context builders sit on top of shared services; API dependencies and database filters enforce access. Appointment scheduling is included.

## Implemented

- Patient signup, invited doctor signup, Argon2 password hashing, short lived JWT access tokens, rotating/revocable refresh tokens, role checks, and administrator verification for doctors.
- Patient-owned records, explicit sharing, doctor-patient relationships, document-level checks, audit events, upload validation, and a configurable external AI data-sharing gate.
- Shared patient/doctor chat with persisted conversations and server-sent event streaming; optional authorized RAG context and source references. Patient chat also returns preliminary structured urgency, reported symptoms, next steps, an exact active clinic specialty match, and up to three active doctors when appropriate.
- **Task-routed AI workflow:** LangGraph dispatches requests to role-aware chat, medical RAG, document/OCR, vision, and clinical-analysis handlers. Doctor and medical-staff chat uses a selected domain specialist followed by a policy/evidence reviewer; clinical analysis coordinates separate patient-record and medical-knowledge evidence agents. These roles can share the configured model; separate models are optional. PostgreSQL checkpoints are user-scoped to conversations and are removed when the conversation is deleted; set `WORKFLOW_CHECKPOINT_ENABLED=false` to disable checkpoint persistence. See [the Vietnamese multi-agent upgrade report](docs/bao-cao-da-tac-tu-bac-si-nhan-vien.md).
- Doctor/admin clinical analysis retrieves patient records and medical knowledge separately, returns structured summaries with source citations, and marks outputs for clinician review. NestJS exposes it at `POST /api/v1/ai/assistant/clinical/analyze`; the staff appointment page renders the four evidence categories and their citation labels.
- PostgreSQL/pgvector plus PostgreSQL full-text search, reciprocal-rank fusion, reranking, authorization filters, medical-knowledge/patient-record corpus scoping, and document type/date filters. Offline retrieval metrics provide Recall@K, Precision@K, MRR, and NDCG@K for labeled datasets.
- PDF, scanned PDF, DOCX, PNG, and JPEG document ingestion. OCR uses local Tesseract; extracted fields include dates and numeric observations with confidence and review status. Doctor corrections are stored as separate review history.
- Vision descriptions through an OpenAI-compatible multimodal endpoint and optional local YOLO object detection. All results are preliminary and require human review.
- Recurring doctor availability, patient appointment requests, 30-minute slot validation, collision checks, doctor acceptance/decline, and cancellation.
- Administrator-managed staff accounts and appointment assignment; assigned staff can view their work queue and check patients in.
- Alembic schema migration, Docker Compose for PostgreSQL, RabbitMQ, API and durable document worker, local or S3/MinIO-compatible object storage, JSON logs, and request audit records.

See [docs/architecture.md](docs/architecture.md) for the target schema, provider boundaries, access policy, and implemented scope.

## Start with Docker

1. Copy `.env.example` to `.env` and set a unique `JWT_SECRET` (at least 32 random characters). Configure a doctor invite code if doctors will register.
2. Start the stack: `docker compose up --build`.
3. The API is at `http://localhost:8000`, docs at `http://localhost:8000/docs`, health at `/api/v1/health`.

Compose runs the Alembic migration before the API/worker. PostgreSQL and RabbitMQ data persist in Docker volumes. Local document files share a volume between API and worker. The default database and RabbitMQ credentials are development-only.

## Run locally on Windows

```powershell
Copy-Item .env.example .env
docker compose up -d db rabbitmq
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\alembic.exe upgrade head
.venv\Scripts\python.exe -m app.run
```

To run the API and durable document worker together on Windows, run `.\run-local.ps1` from this directory. It opens separate PowerShell windows for `app.run` and `app.worker`; keep both running. They use the same `.env`, including its CloudAMQP URL. The database, configured model endpoint, and RabbitMQ service must already be reachable. Without RabbitMQ, uploads use FastAPI's in-process background task for development.

For local image OCR, install Tesseract and set `TESSERACT_CMD` to its executable path. Docker installs Tesseract automatically.

## First administrator and doctor onboarding

Provision an initial administrator from the project directory after the database is migrated:

```powershell
$env:ADMIN_EMAIL = "admin@example.com"
$env:ADMIN_PASSWORD = "use-a-unique-password-at-least-12-chars"
.venv\Scripts\python.exe scripts\create_admin.py
```

Set `DOCTOR_INVITE_CODE` before doctor signup. Doctor accounts remain blocked from protected APIs until an administrator verifies the submitted license through `POST /api/v1/admin/doctors/{doctor_id}/verify`. An admin can then establish a doctor-patient relationship. Doctors configure weekly availability through `PUT /api/v1/appointments/availability`; patients list doctors and available slots before booking.

## Integrate with a primary backend

The AI module can accept the primary backend's HS256 access JWT. Set the same strong `JWT_SECRET` in both services. The backend issues tokens with issuer `clinic-auth`, `sub`/`id`, `accountType`, `authVersion`, and `tokenUse=ACCESS`; the AI module accepts those access-token claims. Before forwarding a user's JWT, the primary backend must synchronize that user with `PUT /api/v1/internal/users/{user_id}` using the `X-Service-Token` header, whose value must match this module's `USER_SYNC_SECRET`. Send the login user's `email`, `fullName`, and `role`, plus `accountType` and `authVersion` from the access token. The sync route also accepts snake_case field names. Map patient accounts through `accountType=PATIENT`; backend roles `ADMIN`/`SUPER_ADMIN` map to module `ADMIN`, and `MANAGER`/`STAFF` map to module `STAFF`. Keep the UUID stable and synchronize `authVersion` whenever it changes so revoked access tokens stop working. Backend doctor accounts are treated as verified by default; override `doctor_verification_status` when needed. The sync endpoint never accepts or stores the user's password. Use a separate random `USER_SYNC_SECRET`, and do not expose it to clients.

## AI and sensitive data configuration

Cloud and local chat/vision providers are independently configured and selectable per call. Configure `OPENAI_API_KEY`, `LLM_MODEL`, and `VISION_MODEL` for cloud. For an OpenAI-compatible local server (such as Ollama or LM Studio), set `LOCAL_BASE_URL` (inside Docker Desktop on Windows, commonly `http://host.docker.internal:11434/v1`), `LOCAL_API_KEY`, `LOCAL_LLM_MODEL`, and `LOCAL_VISION_MODEL`. The local model defaults to Ollama's `gemma4:e4b` tag; environment settings can override it. Then call `POST /api/v1/chat` with `{"message":"...","provider":"local"}` or `{"message":"...","provider":"cloud"}`. Vision accepts the same choice as `?provider=local|cloud`; `GET /api/v1/ai/providers` reports configured choices and models. Leave `DEFAULT_MODEL_PROVIDER` to choose the default when a request omits `provider`.

`ALLOW_EXTERNAL_PHI` defaults to `false`; cloud generation, embeddings, and image analysis are blocked until the deployment explicitly enables external data sharing. Local endpoints are not subject to that cloud gate. Review applicable consent, contract, and privacy requirements before enabling cloud calls. This is a deployment-wide switch, not a per-patient consent workflow. Embeddings are selected separately with `EMBEDDING_PROVIDER=cloud|local|bge_m3`; keep the same embedding model for indexing and querying because vectors from different models cannot safely be mixed. The vector column requires 1024 dimensions. For local BGE-M3 embeddings, install `requirements-ml.txt` and configure `LOCAL_EMBEDDING_MODEL`.

For multilingual, batched reranking, install `requirements-ml.txt` and set `RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. The AI service loads the CrossEncoder once and scores candidates in batches of 16. The first model load requires the Hugging Face checkpoint to be present in the local cache or downloadable by the service.

Clinic staff and managers can use the staff assistant with clinic-wide knowledge bases and create an owner-only `STAFF_INTERNAL` knowledge base for their own documents. Patient chat can retrieve documents from admin-managed `HOSPITAL`, `APPROVED`, and `PUBLIC` knowledge bases, alongside that patient's own documents and explicitly shared files; patients cannot create or manage shared knowledge bases. RAG and attachment access are limited to the signed-in user's documents, explicitly shared documents, and shared clinic knowledge; chat history and workflow checkpoints are scoped to the authenticated user. Staff prompts include a structural reference for the appointment, examination, triage, prescription, medicine, inventory, and stock-transaction schemas, but the schema reference does not grant access to live records. Doctors retain their relationship-scoped clinical retrieval.

Set `STORAGE_BACKEND=s3`, `S3_BUCKET`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` to use Tigris object storage. The default endpoint and region are `https://t3.storage.dev` and `auto`; override them with `AWS_ENDPOINT_URL` and `AWS_REGION` if needed. Legacy `S3_ENDPOINT_URL`, `S3_REGION`, `S3_ACCESS_KEY`, and `S3_SECRET_KEY` names remain supported. The bucket must already exist, and the access key policy needs `s3:PutObject`, `s3:GetObject`, and `s3:DeleteObject` for the configured bucket. Knowledge-base document deletion removes the stored object first; if Tigris rejects deletion, the database record is retained and the API reports an error. Local filesystem storage is for development. Set `YOLO_MODEL_PATH` and install `ultralytics` separately to enable local object detection (`pip install ultralytics`); use reviewed weights. General multimodal image description is not a validated clinical imaging model.

The AI compose stack includes a private, cache-only Redis service. OCR results are cached for 30 seconds per authorized document, and RAG retrieval hits for 30 seconds per user, role, patient scope, and query. Document authorization is checked before serving OCR cache entries and cached RAG hits are rechecked against current document access. OCR review/retry/deletion and RAG reindex/upload/deletion invalidate the relevant cache. To use a managed Redis instead, set `REDIS_URL`; keep it private and use TLS/authentication when the Redis provider supports them.

## Tests and migrations

Run unit/API contract checks with `.venv\Scripts\python.exe -m pytest -q`. Compile and inspect migrations with `.venv\Scripts\python.exe -m compileall -q app alembic scripts tests` and `.venv\Scripts\alembic.exe history`. Apply migrations with `alembic upgrade head`.

## Deployment limits

The project now has a working backend foundation and extensible workflows, but it is not a clinical-certified system. OCR structured fields are heuristic and must be checked. Vision does not provide validated clinical diagnosis. In-memory authentication throttling must be supplemented by a gateway/Redis limiter in multi-worker deployments. Configure TLS, backups, retention, secrets, database/object storage encryption, monitoring, and organization-specific authorization before production use with real patient data.

The AI does not create or modify appointments. It can provide specialty recommendations; booking continues through the existing appointment API, which validates doctor availability, slot collisions, and patient authorization. Live external provider and PostgreSQL/RabbitMQ integration checks are deployment-specific.
