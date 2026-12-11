# Healthcare AI Platform Architecture

## Architecture decisions

Start as a modular monolith: one FastAPI deployment, one PostgreSQL database, and explicit Python module boundaries. Patient and doctor portals call the same `/api/v1` service surface. Each capability is implemented once in the shared Chat, RAG, OCR/Document, and Vision modules; an authenticated principal and an authorization decision are passed into every service operation. Role-specific behavior lives in policies, context builders, prompt templates, and permitted tool registries, never in frontend assumptions or prompts used as access control.

### Shared AI engines and role-aware behavior

The Chat service selects `PatientContextBuilder` or `DoctorContextBuilder` and the matching system prompt from the authenticated role. Chat can run by itself; optional RAG, OCR, and Vision calls are explicit, authorized tools. RAG, OCR, and Vision each expose one capability interface to both portals. Patient requests are limited to public/approved sources, owned documents, and documents explicitly shared with them. Doctor requests may include approved/internal sources and patient records only after a patient relationship and resource permission check. STAFF and ADMIN receive only configured permissions. Retrieved text is untrusted evidence and cannot replace system policy. Generated clinical content is labeled as assistance, includes sources/confidence where available, and is not a diagnosis or a final clinical decision.

### Complete target data model

All entities use UUID primary keys and UTC creation/update timestamps; sensitive reads and changes produce audit events. The implementation will introduce these groups incrementally:

| Group | Entities and relationships |
|---|---|
| Identity | `users` has unique login identity and password hash; `roles` and `permissions` are many-to-many through `user_roles` and `role_permissions`. Profiles are one-to-one `patient_profiles` / `doctor_profiles` linked to users. `doctor_patient_relationships` links doctor and patient profiles with status, scope, and validity dates. |
| Chat | `conversations` belongs to a user and optionally a patient context; `messages` belong to conversations and have ordered role/content/metadata; `memories` are scoped to owner and consent/policy; `prompt_templates` are versioned by role and task. |
| Knowledge / RAG | `knowledge_bases` has visibility/type and owner; `knowledge_base_permissions` grants principal-level access; canonical `documents` have owner, storage reference, classification, version, status, and sharing policy. `document_chunks` belong to documents and carry page/offset metadata; vector embeddings are stored with chunks in pgvector. A document is shared between OCR and indexing rather than duplicated. |
| Processing | `document_processing_jobs` references a document and tracks pipeline/status; `ocr_results` references job/document, extraction version, structured fields and confidence; `vision_analysis_jobs` references the original document or protected object and requester; `vision_analysis_results` references its job and records model/version, structured preliminary output and review state. |
| Platform / audit | `model_configs` stores non-secret provider/model settings; `model_usage_logs`, `agent_executions`, `tool_executions`, and `audit_logs` record bounded metadata, actor, resource, outcome, timing and correlation ID without raw medical content by default. |

Use foreign keys and indexes on ownership, relationship status, document visibility, job status, and timestamps. PostgreSQL is the source of truth. Local development stores files on disk; deployment can use S3/MinIO through the storage adapter. RabbitMQ carries durable document-processing jobs. Redis caching is not enabled yet. pgvector stores 1024-dimensional embeddings alongside chunks.

### Provider interfaces

Business services depend on capability protocols, not vendors: `LLMProvider.generate/stream/tool_call/health_check`; `EmbeddingProvider.embed_text/embed_documents`; `RerankerProvider.rerank`; `VisionProvider.analyze_image/detect_objects`; and `OCRProvider.extract_text/extract_structured_data`. The current LLM/embedding/image-description adapter uses an OpenAI-compatible API; Tesseract handles OCR; YOLO is an optional local detector; hybrid lexical reranking is the default with an optional sentence-transformers cross-encoder. Provider settings select models; secrets come only from environment/secret storage. Hosted provider calls are blocked until the deployment explicitly enables external data sharing.

### Module dependencies

`api -> application services -> domain policies/interfaces -> infrastructure adapters`. Identity supplies the authenticated principal; authorization is a shared domain service used before repository queries, object reads, retrieval, and tool execution. Chat may depend on RAG/OCR/Vision interfaces through an orchestrator/tool registry, while those engines do not depend on Chat. Persistence adapters implement repositories; provider adapters implement provider interfaces. Core configuration/logging/errors are leaf dependencies. Avoid cross-module database access and circular imports.

### API contracts

REST endpoints live under `/api/v1`; request and response bodies use Pydantic schemas and a consistent `{success,data,metadata}` envelope (errors include a stable code, message, and request ID). Authentication includes register/login/refresh/logout and `/users/me`; chat includes create/stream and conversation/message reads/deletion; RAG includes query and knowledge-base/document management; documents include upload/list/detail/status/OCR-result/delete; Vision includes analyze/detect/result; orchestration includes `/ai/execute`; system exposes `/health`. Every resource endpoint authenticates and applies ownership/relationship/document/knowledge-base authorization before reading data. Streaming uses server-sent events with the same safety and access checks before generation starts.

### Isolation and privacy

Enforce tenant/resource filters in repositories and again at object-storage and vector retrieval boundaries; never fetch broad patient data and hope a prompt filters it. Patient document ownership and explicit sharing are distinct grants. Doctor access requires a current authorized relationship or separately granted scope. Audit access to sensitive resources. Encrypt transport and storage in deployment, constrain upload types/sizes, rate-limit public endpoints, expire tokens, hash passwords, and avoid sensitive content in logs. External model disclosure is denied unless an explicit deployment policy permits it. Deletion and retention apply across binaries, chunks, embeddings, and derived outputs.

## Milestone plan

1. **Foundation (current):** package/layout, validated configuration, database engine/session, Alembic, health endpoint, structured logging, Docker Compose and setup documentation.
2. **Identity and authorization:** users/roles/profiles/relationships, password/token flows, resource-level policy.
3. **Chat:** provider protocols/adapters, shared Chat service with role contexts/prompts, conversations/history/streaming.
4. **RAG:** document ingestion, chunking/embedding, pgvector retrieval/reranking/citations with authorization filters.
5. **OCR and documents:** secured object storage, upload and job pipeline, OCR/extraction/review.
6. **Vision:** provider abstraction, image pipeline and preliminary structured results.
7. **Orchestration:** deterministic task selection, policy-aware tool registry, authorized cross-engine workflows.
8. **Production readiness:** hardened deployment, observability, retention/performance controls and expanded coverage.

## Implemented scope and remaining production work

The backend currently contains identity and invited/verified doctor onboarding, role and resource checks, refresh-token rotation/revocation, audit request records, shared role-aware chat, SSE generation, and RAG with authorization-filtered pgvector plus PostgreSQL full-text retrieval, reciprocal-rank fusion, reranking, and source metadata. RAG can scope retrieval to knowledge-base documents or patient records and filter documents by type/date. Offline metrics cover Recall@K, Precision@K, MRR, and NDCG@K for labeled retrieval datasets. Document upload and durable processing, local OCR with review history, preliminary Vision description and optional YOLO detection, and deterministic LangGraph routing to non-streaming and SSE chat, RAG, OCR-result, OCR-status, vision, and clinical-analysis workflows are present. Agent tools use Pydantic input/output schemas, call existing authorization-aware services, and apply a timeout. Clinical analysis is restricted to verified doctors/admins and returns separate record facts, unverified record notes, medical-knowledge summaries, tentative observations, and deterministic source lists; the output requires clinician review and does not provide a diagnosis. The NestJS API exposes this at `/api/v1/ai/assistant/clinical/analyze`; the staff appointment page displays those categories and citation labels. Structured triage output uses conservative emergency phrase rules. Chat workflows use user-scoped PostgreSQL checkpoints; deleting a conversation deletes its checkpoint thread. Patient-facing AI IDs are encrypted as user-scoped UUIDs inside NestJS and mapped back to public conversation IDs. AI does not create or alter appointments; recommendations feed the existing appointment flow and its server-side validation. Triage phrase rules are a safety layer, not a clinically validated emergency detector. A deployment with PostgreSQL and RabbitMQ is required for full integration behavior. Unit and contract tests do not replace a live-database integration run.

Some architecture items remain extension points or deployment responsibilities: Redis rate limiting/cache, per-patient external-data consent and disclosure records, richer database-backed permissions and knowledge-base ACLs, versioned prompt administration, token/model usage accounting, clinically validated imaging models, production object-store provisioning, TLS/key management/backups, retention scheduling, and full DB/API integration and load tests. The configured external-data switch is deployment-wide. The default cross-encoder is lexical; BGE-style reranking can be enabled with the optional ML dependencies and `RERANKER_MODEL`. A general multimodal model is only used for image description and is not represented as a validated diagnostic system.

Milestones 1 through 7 are implemented as backend workflows; milestone 8 is partial and still requires the deployment controls above before use with real patient data.
