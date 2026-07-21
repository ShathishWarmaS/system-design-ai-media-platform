# Design a Generative AI Media Platform (image / video / audio + RAG)

*Note: Diagrams are written in [Mermaid](https://mermaid.js.org/) so GitHub renders them natively.*

We're designing the backend for a product like Midjourney + Runway + ElevenLabs + a ChatGPT-style assistant behind one platform: users submit prompts and get back generated **images, video, and audio**, and can chat with an assistant that answers using **their own documents (RAG)**. The interesting engineering here is nothing like a CRUD app — it's **GPU scheduling, long-running async jobs, multi-modal storage, and a retrieval pipeline**, so that's where we'll spend our time.

## Step 1: Outline use cases and constraints

> Gather requirements and scope the problem.
> Ask questions to clarify use cases and constraints.
> Discuss assumptions.

### Use cases

#### In scope

* **User** submits a text prompt and generates an **image** (text-to-image)
* **User** submits a prompt (and optionally a seed image) and generates a **video** (text/image-to-video)
* **User** generates **audio** — text-to-speech and text-to-music
* **User** uploads documents (PDF, docx, transcripts) that get **indexed for RAG**
* **User** chats with an assistant that answers grounded in their documents (**retrieval-augmented generation**)
* **User** polls / is notified about long-running generation jobs and views a gallery of results
* **Service** enforces per-user quotas, content safety, and high availability

#### Out of scope

* Training / fine-tuning the foundation models (we serve inference only; LoRA fine-tunes noted as an extension)
* Billing and payments internals
* The web/mobile client itself
* Real-time collaborative editing

### Constraints and assumptions

#### State assumptions

* **GPUs are the scarce, expensive resource.** The entire design optimizes for GPU utilization; everything else is cheap by comparison.
* Generation is **slow and asynchronous** — an image is seconds, a video is minutes. Requests cannot be synchronous HTTP; they must be **jobs**.
* Load is **spiky and unpredictable** — must autoscale GPU workers and absorb bursts in a queue without dropping jobs.
* Outputs are **large immutable blobs** (a video can be hundreds of MB); metadata is small.
* Cost per request is high and varies 1000x across modalities — a chat token is ~nothing, a minute of video is dollars of GPU time. **Quotas and prioritization are first-class.**
* RAG retrieval must be **fast (<100 ms)** even though generation is slow.
* 5 million registered users, 500k daily active
* 2 million generation jobs/day (70% image, 20% audio, 10% video)
* 20 million chat (RAG) messages/day
* Eventual consistency fine for galleries; **exactly-once side effects** (don't double-charge GPU, don't lose a paid job) matter

#### Calculate usage

**Clarify with your interviewer if you should run back-of-the-envelope usage calculations.**

* **Job mix per day** (2M jobs):
    * Images: 1.4M/day → ~16 jobs/sec average, ~50/sec peak
    * Audio: 400k/day → ~5/sec
    * Video: 200k/day → ~2.3/sec average but each is expensive
* **GPU-seconds** (the real capacity metric):
    * Image (SDXL-class, ~4s on an A100): 1.4M * 4s = **5.6M GPU-s/day**
    * Audio (~2s): 400k * 2s = 0.8M GPU-s/day
    * Video (~120s for a few seconds of clip): 200k * 120s = **24M GPU-s/day** ← video dominates cost despite being 10% of jobs
    * Total ≈ **30.4M GPU-s/day** = ~352 GPU-seconds of work per wall-clock second → you need **~350+ A100-equivalents running flat out**, more for peak/headroom. This single number drives the whole capacity plan.
* **Storage**:
    * Image: 1.4M * 2 MB = 2.8 TB/day
    * Audio: 400k * 3 MB = 1.2 TB/day
    * Video: 200k * 100 MB = **20 TB/day** → ~7.3 PB/year → tiering is mandatory
* **RAG**:
    * 20M chat msgs/day → ~230 retrievals/sec average, ~700/sec peak against the vector DB
    * Assume 5M users * 50 docs * 20 chunks = **5 billion vector chunks**; at 1536-dim float32 that's ~30 KB/vector metadata + 6 KB/vector → the vector index is the biggest "hot" datastore, ~30 TB, must be sharded

Handy conversion guide:

* 1 request/sec = 2.5 million requests/month
* 1 A100 ≈ processes one SDXL image every ~4s ≈ ~21k images/day at 100% utilization

## Step 2: Create a high level design

> Outline a high level design with all important components.

```mermaid
flowchart TB
    Client[Client]
    LB[API Gateway<br/>auth, rate limit, quota]
    JobAPI[Job API<br/>submit / status]
    ChatAPI[Chat / RAG API]
    SafetyIn[Safety Filter<br/>prompt moderation]
    JobDB[(Job DB<br/>SQL: job state)]
    Queue[[Job Queue<br/>priority by modality/tier]]
    Sched[GPU Scheduler /<br/>Autoscaler]

    subgraph Workers[GPU Worker Fleet]
        ImgW[Image Workers<br/>SDXL / Flux]
        VidW[Video Workers<br/>diffusion transformer]
        AudW[Audio Workers<br/>TTS / music]
    end

    ModelReg[(Model Registry - MLflow<br/>weights in blob store)]
    Blob[(Object Store<br/>generated media)]
    CDN[CDN]
    Notify[Notifier<br/>webhook / websocket]

    subgraph RAG[RAG Subsystem]
        Ingest[Ingestion Workers<br/>parse, chunk, embed]
        Embed[Embedding Model]
        VDB[(Vector DB<br/>sharded ANN index)]
        DocStore[(Doc / Chunk Store)]
        LLM[LLM Inference<br/>generation]
    end

    Client --> LB
    LB --> JobAPI
    LB --> ChatAPI
    JobAPI --> SafetyIn --> Queue
    JobAPI --> JobDB
    Queue --> Sched --> Workers
    Workers --> ModelReg
    Workers --> Blob
    Workers --> JobDB
    Workers --> Notify --> Client
    Blob --> CDN --> Client

    ChatAPI --> Embed --> VDB
    ChatAPI --> DocStore
    ChatAPI --> LLM
    VDB --> ChatAPI
    Client -. upload docs .-> Ingest
    Ingest --> Embed
    Ingest --> VDB
    Ingest --> DocStore
```

Key architectural decisions:

* **Everything generative is a job, not a request.** The API returns a `job_id` immediately (`202 Accepted`); a queue decouples spiky submission from finite GPU capacity; workers push results to blob storage and notify the client. This is the single most important shape of the system.
* **Separate the control plane (cheap, stateless, always-on: APIs, queue, DB) from the data plane (expensive, autoscaled: GPU workers).** They scale on completely different signals.
* **Model weights live in a registry/blob store, not baked into worker images** — so we can roll out a new model version without rebuilding the fleet, and workers warm-load weights on start.
* **RAG is its own subsystem** with an offline path (ingest → chunk → embed → index) and an online path (retrieve → augment → generate). The online path is latency-critical; the offline path is throughput-critical.

## Step 3: Design core components

> Dive into details for each core component.

### Use case: User submits a generation job

Flow:

1. Client `POST /v1/generations` with `{modality, model, prompt, params}`
1. **API Gateway** authenticates, checks the user's **quota/rate limit** (a generation costs "credits"; deny early if the user is out)
1. **Job API** runs a synchronous **prompt safety filter** (fast text classifier) — reject disallowed prompts before spending any GPU
1. Job API writes a `jobs` row with `status=queued`, generates a `job_id`, and enqueues a message onto the **priority Job Queue**
1. Returns `202` with `job_id` and a status URL immediately
1. A **GPU Worker** for that modality pulls the job, loads the model (from a warm local cache or the Model Registry), runs inference, writes the output blob to the **Object Store**, updates `jobs.status=succeeded` with the output key, and fires the **Notifier**
1. Client learns of completion via **WebSocket push** (preferred) or **polling** `GET /v1/generations/{job_id}` (fallback)

`jobs` table:

```sql
CREATE TABLE jobs (
    job_id BIGINT NOT NULL,           -- Snowflake, time-sortable
    user_id BIGINT NOT NULL,
    modality TINYINT NOT NULL,        -- 0=image, 1=video, 2=audio
    model_id VARCHAR(64) NOT NULL,    -- e.g. "sdxl-1.0", "flux-dev"
    params JSON NOT NULL,             -- seed, steps, cfg, resolution, duration
    status TINYINT NOT NULL,          -- 0=queued,1=running,2=succeeded,3=failed,4=canceled
    priority TINYINT NOT NULL,        -- derived from user tier + modality
    output_key VARCHAR(255),          -- object store key when done
    gpu_seconds FLOAT,                -- actual cost, for billing/analytics
    attempts TINYINT NOT NULL DEFAULT 0,
    idempotency_key VARCHAR(64),      -- client-supplied; dedupe retries
    created_at TIMESTAMP NOT NULL,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    PRIMARY KEY (job_id),
    UNIQUE INDEX idx_idem (user_id, idempotency_key),  -- exactly-once submit
    INDEX idx_user_created (user_id, job_id)           -- user's gallery
);
```

API:

```bash
$ curl -X POST https://api.example.com/v1/generations \
    -H "Authorization: Bearer <token>" \
    -H "Idempotency-Key: 9f1c-..." \
    -d '{"modality":"image","model":"sdxl-1.0",
         "prompt":"a red fox in snow, cinematic",
         "params":{"width":1024,"height":1024,"steps":30,"seed":42}}'
```

```json
{ "job_id": "8231...", "status": "queued", "poll_url": "/v1/generations/8231...", "estimated_seconds": 6 }
```

The **`Idempotency-Key`** is what makes submit exactly-once: a client retry (flaky network) re-hits the unique index and returns the existing job instead of charging the user twice.

### Use case: GPU scheduling and the worker fleet (the heart of the system)

This is where a generic "workers pull from a queue" answer isn't enough. The problems:

* **Heterogeneous, expensive hardware.** Video needs 80 GB GPUs; image fits on smaller ones. Route jobs to the right pool.
* **Cold starts are brutal.** Loading a multi-GB model into GPU memory takes 10–60s. You cannot pay that per job.
* **Fairness + priority.** A free user's 100 queued images must not starve a paying user's one video, and vice versa.

Design:

* **Modality-specific worker pools**, each autoscaled independently on its own queue depth / GPU-seconds backlog. Video's pool is small and pricey; image's is large.
* **Model affinity / warm pools.** Workers keep the most-used model resident in VRAM. The scheduler prefers routing a `sdxl-1.0` job to a worker that already has `sdxl-1.0` loaded — treat "which weights are hot on which GPU" like a cache and route for hits. Rarely-used models get **cold-loaded on demand** and evicted (LRU) under VRAM pressure.
* **Priority queue with fairness.** Effective priority = f(user tier, modality SLA, age). Age-based boosting prevents starvation — a long-waiting free job eventually outranks fresh premium jobs. Implement as multiple queues (premium / standard / batch) with weighted draining, or a scored priority queue.
* **Batching for throughput.** Image/embedding inference is far more GPU-efficient batched. Workers pull *N* compatible jobs (same model, similar params) and run them as one batch — the classic latency-vs-throughput knob: bigger batches, higher throughput, higher tail latency.
* **Preemption & checkpointing for video.** A 2-minute video job holding a premium GPU can be checkpointed at a diffusion step and resumed, so we can preempt for a higher-priority job without losing all the work.
* **Autoscaling signal = queue backlog in GPU-seconds, not job count** (one video ≠ one image). Scale up when projected wait exceeds the SLA; scale to a floor (not zero) for popular models to keep them warm.

```mermaid
flowchart LR
    Q[(Priority Queue<br/>premium / standard / batch)]
    S{Scheduler}
    subgraph ImagePool[Image Pool - large, autoscaled]
      I1[worker: sdxl warm]
      I2[worker: flux warm]
    end
    subgraph VideoPool[Video Pool - small, 80GB GPUs]
      V1[worker: svd warm]
    end
    Q --> S
    S -->|model affinity + batch| ImagePool
    S -->|route by VRAM need| VideoPool
    ImagePool --> B[(Object Store)]
    VideoPool --> B
```

### Use case: retrieving results, notifications, and storage

* Outputs go to the **Object Store** under `outputs/{user_id}/{job_id}.{ext}`; served through a **CDN** with signed URLs (private by default — a user's generations aren't public).
* Completion is pushed over **WebSocket**; polling is the fallback. For server-to-server users, a **webhook** (with retries + HMAC signature) fires on completion.
* Large videos are streamed to blob storage in **multipart** chunks so a worker never holds the whole file in memory.
* Storage tiering: hot (last 30 days) on standard storage behind CDN; cold generations moved to infrequent-access/glacier; thumbnails/previews kept hot even after the original is archived.

### Use case: document ingestion for RAG (offline path)

When a user uploads documents, we build a searchable index. This is a **throughput-oriented batch pipeline**, decoupled from chat:

1. Upload lands in blob storage; an `ingest` job is enqueued
1. **Ingestion Worker**: extract text (PDF/OCR/docx/transcript), **clean & chunk** it (e.g., ~500-token chunks with overlap, respecting structure like headings)
1. Each chunk is sent to the **Embedding Model** (batched) → a dense vector
1. Vectors + metadata are **upserted into the Vector DB**; raw chunk text is stored in the **Chunk Store** (the vector index holds ids/vectors; text is fetched separately at answer time)
1. Mark the document `indexed`; the user can now query it

```sql
CREATE TABLE chunks (
    chunk_id BIGINT NOT NULL,
    doc_id BIGINT NOT NULL,
    user_id BIGINT NOT NULL,          -- tenant isolation for retrieval
    ordinal INT NOT NULL,             -- position within doc
    text TEXT NOT NULL,
    token_count INT NOT NULL,
    embedding_version SMALLINT NOT NULL,  -- which embed model; enables re-index
    created_at TIMESTAMP NOT NULL,
    PRIMARY KEY (chunk_id),
    INDEX idx_doc (doc_id, ordinal)
);
```

Vector DB record: `{ id: chunk_id, vector: float[1536], namespace: user_id, metadata: {doc_id, embedding_version} }`.

**Tenant isolation is critical**: every vector is tagged with `user_id` (namespace), and retrieval is always filtered to the requesting user — one tenant must never retrieve another's chunks.

### Use case: chat with RAG (online path)

Latency-critical: retrieval + generation must feel interactive even though generation is token-streamed.

1. Client `POST /v1/chat` with the message + conversation id
1. **Chat API** embeds the query with the *same* embedding model/version used at ingest
1. **ANN search** in the Vector DB, filtered to `namespace=user_id`, top-k (e.g., k=8) nearest chunks
1. Optional **re-ranking**: a cross-encoder re-scores the k candidates for relevance and keeps the best few (improves grounding quality)
1. Fetch chunk text from the Chunk Store; **assemble the prompt**: system instructions + retrieved context + conversation history + user query, trimmed to the context window
1. **LLM inference** generates the answer, **streaming tokens** back over SSE/WebSocket; citations map back to `chunk_id`/`doc_id`
1. Log the retrieval + answer for evaluation and caching

```bash
$ curl -N -X POST https://api.example.com/v1/chat \
    -H "Authorization: Bearer <token>" \
    -d '{"conversation_id":"c_88","message":"What did our Q3 report say about churn?"}'
# streams: token by token, plus a citations block referencing doc_id/chunk_id
```

```mermaid
sequenceDiagram
    participant U as User
    participant C as Chat API
    participant E as Embedder
    participant V as Vector DB
    participant R as Re-ranker
    participant D as Chunk Store
    participant L as LLM
    U->>C: query
    C->>E: embed(query)
    E->>V: ANN search (namespace=user, top-k)
    V-->>C: candidate chunk_ids
    C->>R: re-rank candidates
    R-->>C: best chunks
    C->>D: fetch chunk text
    C->>L: prompt = system + context + history + query
    L-->>U: stream tokens + citations
```

**LLM serving details worth mentioning:** a dedicated inference server (e.g., vLLM-style) with **continuous batching** and **KV-cache** so many chat streams share GPUs efficiently; prompt/prefix caching for the shared system preamble; token streaming to hide latency.

## Step 4: Scale the design

> Identify and address bottlenecks, given the constraints.

```mermaid
flowchart TB
    Client --> GW[API Gateway<br/>autoscaled, stateless]
    GW --> Ctrl[Control plane APIs<br/>autoscaled]
    Ctrl --> JQ[[Job Queue<br/>partitioned by modality+priority]]
    JQ --> AS[Autoscaler<br/>signal: GPU-seconds backlog]
    AS --> GPUimg[Image GPU pool]
    AS --> GPUvid[Video GPU pool<br/>spot + on-demand mix]
    AS --> GPUaud[Audio GPU pool]
    AS --> GPUllm[LLM/embed pool<br/>continuous batching]
    GPUimg --> OS[(Object Store<br/>tiered)]
    GPUvid --> OS
    OS --> CDN
    GPUllm --> VDB[(Vector DB<br/>sharded by tenant)]
    Ctrl --> Cache[(Result + retrieval cache)]
    Ctrl --> SQL[(Job DB<br/>sharded by user_id + read replicas)]
```

**Important: Do not jump straight to the final design.** State you would: 1) load-test each modality independently, 2) profile GPU utilization and queue wait, 3) address the binding constraint, evaluating trade-offs, 4) repeat.

### Bottleneck: GPU capacity and cost (the dominant one)

* **Utilization is the whole game.** Idle GPUs burn money; the scheduler's batching + warm-model routing targets high utilization. Track GPU-seconds/job and utilization % as top-line metrics.
* **Mixed capacity:** baseline on **reserved/on-demand** GPUs sized to the floor; burst on **spot/preemptible** GPUs for batch-tier and retryable jobs (checkpointing makes spot preemption survivable). Video especially benefits from spot for non-urgent jobs.
* **Right-size hardware per modality** — don't run image jobs on 80 GB video GPUs. Separate pools prevent this mismatch.
* **Model optimization** as capacity multipliers: quantization, distillation (fewer diffusion steps), TensorRT/compiled kernels, speculative decoding for the LLM. Each effectively adds capacity without new hardware.
* **Multi-region GPU availability:** GPUs are supply-constrained; run pools across regions/clouds and route jobs to where capacity exists, respecting data-residency.

### Bottleneck: spiky load and long jobs

* The **queue is the shock absorber** — submissions never block on GPU availability; the queue absorbs bursts and the autoscaler catches up. Set a max queue age SLA per tier; shed or downgrade batch-tier work first under sustained overload.
* **Backpressure via quotas:** when the system is saturated, quota/credit checks at the gateway naturally throttle new work fairly, rather than letting the queue grow unbounded.
* **Job timeouts + retries** with `attempts` cap; poisoned jobs (repeatedly failing, e.g., OOM) go to a dead-letter queue for inspection instead of looping forever.

### Bottleneck: vector search at 5B chunks / 700 QPS

* **Shard the Vector DB by tenant (`user_id`)** — each user's search touches only their shard/namespace, keeping ANN latency low and giving natural isolation. Large tenants get dedicated shards.
* **ANN index choice** (HNSW / IVF-PQ) trades recall vs memory vs latency; product quantization compresses vectors to fit the ~30 TB index in RAM across the fleet.
* **Replicas** of hot shards for read throughput; embeddings are immutable so replicas are trivial to add.
* **Cache retrievals:** identical/similar queries (normalized) reuse cached top-k results; big win for FAQ-like repeated questions.
* **Re-indexing path:** `embedding_version` on every chunk lets us roll out a better embedding model by re-embedding in the background and cutting over, without downtime.

### Bottleneck: LLM/chat throughput

* **Continuous batching + paged KV-cache** on the inference servers to pack many concurrent streams per GPU.
* **Prefix/prompt caching** for the shared system prompt and repeated context.
* **Semantic + exact response caching** for common questions.
* **Token streaming** so perceived latency is the time-to-first-token, not full completion.

### Bottleneck: storage growth (7+ PB/year of video)

* Aggressive **tiering** (hot → IA → glacier) driven by last-access; keep only thumbnails/previews hot long-term.
* **Dedup** identical generations (same model+params+seed → deterministic output) via a content hash; serve the cached blob instead of regenerating — saves both GPU and storage.
* Lifecycle policies auto-expire free-tier outputs after N days.

### Availability, safety, and correctness

* Control plane (APIs, queue, DB) is HA and stateless-scaled; **the queue is the durability boundary** — an accepted job survives worker crashes and is retried (at-least-once delivery + idempotent workers ⇒ effectively-once side effects, guarded by `job_id`).
* **Job DB sharded by `user_id`** with read replicas for gallery reads; job state transitions are the source of truth.
* **Safety at both ends:** prompt moderation before GPU spend, and output moderation (NSFW/deepfake/voice-cloning-consent classifiers) before results are released — a generated blob is quarantined until it passes.
* **Graceful degradation:** if the video pool is saturated, still serve image/audio/chat; if re-ranking is down, fall back to raw ANN results; if the LLM is overloaded, queue chat with a "thinking" state rather than erroring.
* **Cost guardrails:** per-user and global spend caps; a runaway loop can't drain the GPU budget.

## Step 5: Cloud implementation (AWS and GCP)

> Map every abstract component to concrete managed services. In an interview, showing you can name the real building blocks — and *why* you'd pick one — is what separates a whiteboard sketch from a deployable design.

### Component-to-service mapping

| Component (abstract) | AWS | GCP | Notes / why |
|---|---|---|---|
| **Edge / CDN** (serve media) | CloudFront | Cloud CDN (+ Media CDN for video) | Signed URLs/cookies for private outputs; GCP **Media CDN** is purpose-built for large video egress |
| **DNS + global routing** | Route 53 | Cloud DNS + Cloud Load Balancing | Latency-based routing to the nearest region |
| **API Gateway / edge** | API Gateway or ALB + WAF | API Gateway / Apigee or HTTPS LB + Cloud Armor | WAF/Cloud Armor for rate-limit + DDoS at the edge |
| **Control-plane compute (CPU, stateless APIs)** | EKS or ECS Fargate; Lambda for light endpoints | GKE or Cloud Run | Containerized, autoscaled, no GPUs — cheap tier |
| **GPU worker fleet (data plane)** | EKS GPU node groups on EC2 P5/P4d/G5; or SageMaker Async Inference | GKE GPU node pools on A3/A2/G2; or Vertex AI Prediction | See GPU table below — this is the expensive tier |
| **Job queue (priority, durable)** | SQS (+ separate queues per tier) or Amazon MQ | Pub/Sub or Cloud Tasks | Cloud Tasks gives per-queue rate control; SQS FIFO for ordering where needed |
| **Async job orchestration** | Step Functions / SageMaker Async Inference | Workflows / Vertex AI Pipelines | For multi-stage video jobs (gen → upscale → encode) |
| **Object store (media blobs)** | S3 (Standard → IA → Glacier) | Cloud Storage (Standard → Nearline → Coldline → Archive) | Lifecycle rules drive tiering; multipart/resumable uploads for video |
| **Job DB (SQL, sharded)** | Aurora PostgreSQL (+ read replicas) | Cloud SQL for PostgreSQL or AlloyDB | AlloyDB/Aurora scale reads via replicas; shard by `user_id` |
| **Metadata / high-write (likes, events)** | DynamoDB | Firestore / Bigtable | Bigtable for very high write throughput |
| **Vector DB (RAG index)** | OpenSearch (k-NN), Aurora `pgvector`, or Pinecone/Weaviate on EKS | Vertex AI Vector Search (ScaNN), AlloyDB `pgvector`, or Weaviate on GKE | Vertex Vector Search (ScaNN) is fully managed ANN; self-host for cost control at scale |
| **Cache (results, retrieval, KV)** | ElastiCache (Redis) | Memorystore (Redis) | Retrieval cache + result dedup + session state |
| **Chunk / document store** | S3 + DynamoDB | Cloud Storage + Firestore | Raw text separate from vectors |
| **Model registry + experiment tracking** | **MLflow** (self-hosted or SageMaker-managed) backed by S3 + ECR; SageMaker Model Registry | **MLflow** on GKE/Vertex backed by Cloud Storage + Artifact Registry; Vertex Model Registry | **MLflow** is the cloud-agnostic choice — tracks experiments, versions models, and stores weights in the blob store; workers resolve a model version from the MLflow registry and warm-load it onto the GPU |
| **Embedding / LLM managed option** | Amazon Bedrock | Vertex AI (Gemini, embeddings) | Use managed inference to avoid running your own LLM fleet early on |
| **Streaming (chat tokens, notifications)** | API Gateway WebSocket / AppSync | Cloud Run WebSockets / Firebase | SSE/WebSocket for token streaming |
| **Pub/sub for completion events** | EventBridge + SNS | Pub/Sub + Eventarc | Fan-out completion to webhook + websocket + email |
| **Autoscaling signal / metrics** | CloudWatch + KEDA on EKS | Cloud Monitoring + KEDA/HPA on GKE | Scale GPU pools on **queue backlog in GPU-seconds**, custom metric |
| **Secrets / auth** | Cognito + Secrets Manager + IAM | Identity Platform + Secret Manager + IAM | Per-service least-privilege roles (IRSA on EKS / Workload Identity on GKE) |
| **Observability** | CloudWatch, X-Ray, Managed Grafana | Cloud Logging/Trace, Managed Prometheus + Grafana | Track GPU util %, queue age, tokens/sec, p99 |

### GPU/CPU instance selection (the cost-critical choice)

| Workload | AWS instance | GCP instance | GPU | Why |
|---|---|---|---|---|
| **Video generation** (large diffusion transformer) | p6-b200 (B200) / p5e (H200) / p5 (H100) | a4 (B200) / a3-ultragpu (H200) / a3-highgpu (H100) | **B200 / H200 / H100** | Video is the VRAM + compute hog. **H200's 141 GB HBM3e** holds longer clips / bigger batches than H100's 80 GB; **B200 (Blackwell)** roughly doubles throughput and adds FP4 for the newest models. Reserve B200/H200 for video and premium tiers |
| **Image generation** (SDXL/Flux) | g6e (L40S) / g5 (A10G) | g2 (L4) | L40S / A10G / L4 | Image inference doesn't need Hopper/Blackwell — L4/L40S give the best throughput/$; keep the flagship GPUs for video/LLM |
| **LLM + embeddings serving** | p5e (H200) / p5 (H100) / Inferentia2 (inf2) | a3-ultragpu (H200) / Cloud TPU v5e/v6e | **H200 / H100** or Inferentia2 / TPU | **H200's larger, faster HBM3e is ideal for KV-cache-bound LLM serving** — more concurrent streams per GPU. B200 for the largest models; Inferentia2/TPU as $/token cost levers |
| **Audio (TTS/music)** | g6/g5 (L4/A10G) | g2 (L4) | L4 / A10G | Small models, cheap GPUs suffice |
| **CPU preprocessing & control plane** | c7g/c8g (Graviton), Fargate | c3/c4 (Intel/AMD), Cloud Run | none | Dedicated CPU fleet — see below |

**GPU generation cheat-sheet:** **H100** (80 GB HBM3) is the workhorse baseline. **H200** (141 GB HBM3e, ~1.4x memory bandwidth) is a drop-in upgrade that helps anything memory-bound — LLM KV-cache and long-video diffusion — with no code change. **B200** (Blackwell, ~2x H100 throughput, FP4/FP8, 192 GB) is the top tier for the heaviest video and largest LLMs; it's scarce and pricey, so pin it to premium/video pools and keep image/audio on L4/L40S.

### CPU preprocessing — we handle this ourselves (don't burn GPU on it)

A common mistake is doing prep work on the GPU box. **GPUs should only run model forward passes.** Everything around them is CPU work on a separate, cheap, aggressively-autoscaled fleet (Graviton/Fargate on AWS, Cloud Run/`c4` on GCP), decoupled by the queue so CPU and GPU scale independently:

* **RAG ingestion (CPU-bound):** document download, format detection, **text extraction / OCR**, cleaning, **chunking** (token-aware splitting with overlap, respecting headings/structure), dedup, and language detection. Only the final **embedding** step touches a GPU (and even that can batch across many docs). Chunking millions of docs is pure CPU throughput — run it on Graviton for cost.
* **Media pre/post-processing (CPU-bound):** input image/video **decode, resize, normalize** before generation; **thumbnail/preview generation**, **transcoding** (ffmpeg to H.264/H.265/AV1, HLS/DASH packaging), watermarking, and container muxing after generation. None of this needs a GPU (optionally NVENC hardware transcode only if volume is huge).
* **Prompt-side CPU work:** tokenization, prompt assembly, safety pre-classification (small CPU models), and request validation happen before the job ever reaches a GPU worker.
* **Why separate fleets:** ingestion is spiky and embarrassingly parallel; generation is GPU-bound and expensive. Splitting them means a burst of document uploads scales the cheap CPU pool without touching (or starving) the GPU pool, and a GPU worker never blocks on ffmpeg. Chunk/transcode jobs ride the same durable queue, so they're retryable and autoscale on backlog just like generation jobs.

Capacity strategy on either cloud:

* **Reserved/committed-use for the floor, on-demand for steady peaks, Spot/Spot VMs for the batch tier.** AWS **Spot** and GCP **Spot VMs** are 60–90% cheaper but preemptible — safe because video jobs are **checkpointed** and all jobs are **retryable** from the queue.
* **Capacity reservations** (AWS ODCR / GCP reservations) or **EC2 Capacity Blocks for ML** to guarantee scarce H100s for peak windows.
* **Cluster autoscaler + Karpenter (AWS)** / **GKE node auto-provisioning (GCP)** scale GPU node pools; **KEDA** scales pods on the custom GPU-seconds-backlog metric, not CPU.
* **Multi-region** GPU pools (GPUs are supply-constrained); route jobs to whichever region has free capacity, honoring data residency.

### Model lifecycle with MLflow (registry + versioning + rollout)

Weights don't belong baked into worker images, and "which model version is live" must be auditable. We use **MLflow** as the cloud-agnostic control point for the model layer:

* **Model Registry:** every model (`sdxl-1.0`, `flux-dev`, the TTS model, the embedding model, the served LLM) is a registered MLflow model with versioned stages (`Staging` → `Production` → `Archived`). The actual weights live in the blob store (S3 / Cloud Storage); MLflow holds the metadata, lineage, and pointer.
* **Warm-load path:** a GPU worker boots, asks MLflow for the current `Production` version of the model it serves, pulls those weights from blob storage into VRAM, and reports ready. Promoting a new version in MLflow + a rolling restart is the entire model rollout — no fleet rebuild.
* **Experiment tracking:** fine-tunes / LoRA adapters and eval runs are logged to MLflow (params, metrics, artifacts), so model quality is comparable across versions before promotion.
* **Safe rollout:** because the registry is the single source of truth for "what's live," canary a new version to a fraction of the fleet, watch quality/latency metrics, then promote or roll back by flipping the MLflow stage.
* **`model_id` in the `jobs` table maps to an MLflow model version**, so every generated asset is traceable to the exact weights that produced it — important for reproducibility, billing, and safety audits.

MLflow runs as a service (backed by Postgres for its metadata + blob store for artifacts) on EKS/GKE; on AWS you can also use the managed **MLflow on SageMaker**, and Vertex/​SageMaker native registries are fine alternatives — MLflow is chosen here so the same MLOps workflow works identically on both clouds.

### Concrete data-plane flow, AWS example

```mermaid
flowchart TB
    U[Client] --> R53[Route 53]
    R53 --> CF[CloudFront + WAF]
    CF --> ALB[ALB]
    ALB --> API[EKS Fargate<br/>Job/Chat API]
    API --> DDB[(DynamoDB / Aurora<br/>job state)]
    API --> SQS[[SQS priority queues]]
    SQS --> KEDA[KEDA + Karpenter<br/>scale on backlog]
    KEDA --> GPU[EKS GPU nodes<br/>p6-b200 / p5e / g6e<br/>spot+on-demand]
    GPU --> S3[(S3 media<br/>lifecycle to Glacier)]
    S3 --> CF
    GPU --> WS[API Gateway WebSocket<br/>completion push]
    API --> OS2[(OpenSearch k-NN<br/>vector search)]
    API --> BR[Bedrock<br/>LLM + embeddings]
    API --> EC[(ElastiCache<br/>retrieval + result cache)]
```

The GCP topology is the mirror image: **Cloud DNS → Cloud CDN/Media CDN + Cloud Armor → HTTPS LB → Cloud Run/GKE APIs → Pub/Sub → GKE GPU node pools (A3/G2, Spot) → Cloud Storage → Vertex Vector Search + Vertex AI (Gemini) → Memorystore**.

### Choosing between them / hybrid

* **GCP leans strong** for this workload: **Vertex AI Vector Search (ScaNN)** and **Media CDN** are unusually good fits for RAG + video egress, and **TPUs** offer a cost lever for LLM serving.
* **AWS leans strong** on breadth and GPU availability: **Bedrock** for managed models, **Inferentia2** for cheap inference, the widest EC2 GPU catalog, and **EC2 Capacity Blocks** for guaranteed H100 access.
* **Multi-cloud** is worth mentioning specifically because **GPU supply is the constraint** — running worker pools on both clouds (with a cloud-agnostic queue + Kubernetes) lets you burst wherever H100s are available. Keep the object store as the source of truth and replicate across clouds only for hot data to control egress cost.
* **Egress is a real cost** for a media platform — CDN offload (>90% hit rate on immutable blobs) and keeping generation close to storage matter as much as GPU cost.

### Extensions to discuss if time allows

* **Fine-tuning / LoRA per user** — store lightweight adapters in the Model Registry, hot-swap onto a base model at inference (adapter routing on the warm pool).
* **Multi-modal RAG** — retrieve over image/audio embeddings, not just text.
* **Evaluation & feedback loops** — log (prompt, retrieval, output, user rating) to improve prompts, re-ranking, and model selection.
* **Provenance / watermarking** (e.g., C2PA) on generated media.
