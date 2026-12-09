# Enterprise AI Customer Intelligence & Operations Platform

An end-to-end enterprise AI platform that combines document ingestion,
retrieval-augmented generation (RAG), conversational memory, and a
tool-using business operations agent with human-in-the-loop (HITL)
approvals.

> **Project status:** The Day 10 production-readiness tasks have been
> implemented and tested in the development environment. See
> [Verification and test results](#verification-and-test-results). This
> README describes the implementation and checks recorded during
> development; it is not a claim of an independent production security
> audit.

## Table of contents

- [Overview](#overview)
- [Implemented capabilities](#implemented-capabilities)
- [Technology stack](#technology-stack)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Configuration](#configuration)
- [Run locally with Docker Compose](#run-locally-with-docker-compose)
- [Access the services](#access-the-services)
- [Authentication and roles](#authentication-and-roles)
- [API health check](#api-health-check)
- [Run tests](#run-tests)
- [Verification and test results](#verification-and-test-results)
- [Security and data handling](#security-and-data-handling)
- [Troubleshooting](#troubleshooting)

## Overview

The platform brings enterprise documents and operational workflows into
one application. It uses a FastAPI backend, PostgreSQL for application
data and conversation history, Qdrant for vector search, and a
browser-based frontend.

The agent follows a ReAct-style cycle: reason about the request, select
an available tool, observe the result, and continue until it can return
a response or needs human approval. Medium-risk operations can pause for
an administrator's decision. The agent resumes after approval, and the
workflow is recorded in the audit trail.

## Implemented capabilities

### Document intelligence and RAG

- Ingests and chunks enterprise documents.
- Creates embeddings using `all-MiniLM-L6-v2`.
- Stores and retrieves document vectors through Qdrant.
- Uses retrieved document content to answer questions.
- Can identify conflicting information across retrieved policy
    documents rather than silently choosing one.

### Conversational AI and memory

- FastAPI conversation endpoints.
- PostgreSQL-backed conversation and message persistence.
- Conversation context and summarisation components.
- Agent state persistence for approval and resumption workflows.

### Business operations agent

- ReAct-style agent loop with a registered tool set.
- Tool input validation and execution controls.
- Risk-based approval workflow.
- Human approval and rejection handling.
- Agent resumption after approval.
- Audit events for conversation and approval lifecycle actions.

### Security and access control

- JWT authentication.
- Admin, Analyst, and Viewer roles.
- Role-based authorization on protected endpoints.
- API rate limiting on selected sensitive endpoints.
- Input validation and prompt-injection checks.
- Output validation.
- Security response headers and generic client-facing error handling.
- Structured application logging and request IDs.

### Web interface

- Browser-based interface served by the FastAPI application.
- Login and role-aware UI behavior.
- Conversation and approval workflow views.

## Technology stack

  -----------------------------------------------------------------------
  Area Technologies
  ----------------------------------- -----------------------------------
  Language Python 3.11

  API FastAPI, Uvicorn, Pydantic

  Relational database PostgreSQL 16

  Vector database Qdrant

  Embeddings Sentence Transformers,
                                      `all-MiniLM-L6-v2`

  LLM provider NVIDIA API (OpenAI-compatible
                                      client configuration)

  Retrieval and document processing LangChain text splitters,
                                      rank-bm25, PyMuPDF, python-docx

  Authentication PyJWT

  Rate limiting SlowAPI

  Frontend HTML, CSS, JavaScript

  Containers Docker, Docker Compose

  Testing pytest
  -----------------------------------------------------------------------

## Architecture

``` text
Browser
   |
   v
FastAPI application (authentication, RBAC, rate limits, API routes)
   |
   +---- Conversation / Agent services
   | |
   | +---- Reasoner and ReAct agent loop
   | +---- Tool registry and secure tool executor
   | +---- Approval manager / resumption service
   | +---- Input and output guardrails
   | +---- Audit logger
   |
   +---- PostgreSQL
   | +---- Conversations and messages
   | +---- Approval requests and agent state
   | +---- Conversation summaries
   | +---- Audit events
   |
   +---- Qdrant
             +---- enterprise_ai_chunks collection
```

## Repository structure

The following is the known top-level structure based on the project
configuration and files documented during development. Run the
PowerShell inspection command below to confirm the complete current tree
before committing.

``` text
enterprise_ai_platform/
├── src/
│ ├── api/
│ ├── analytics/
│ ├── agent/
│ ├── approval/
│ ├── audit/
│ ├── database/
│ ├── document_analysis/
│ ├── ingestion/
│ ├── ml/
│ ├── nlp/
│ ├── observability/
│ ├── rag/
│ └── security/
│ 
├── frontend/
│ ├── index.html
│ ├── styles.css
│ └── app.js
├── tests/
├── data/
│ ├── raw/ # Local source data
│ └── processed/ # Generated/processed data
├── artifacts/ # Generated model/artifact files
├── requirements.txt 
├── requirements-docker.txt 
├── .env.example 
├── .env 
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── docker-compose.override.yml
└── README.md
```

The directory names above are based on the supplied configuration and
previously discussed project files. Do not create empty folders solely
to match this diagram. Update the diagram if your actual repository
differs.

## Prerequisites

- Windows 10/11 or another supported Docker host.
- Python 3.11.
- Git.
- Docker Desktop with Docker Compose.
- NVIDIA API credentials for the configured LLM provider.
- Hugging Face token if required by the configured model downloads or
    gated resources.

Check installations in PowerShell:

``` powershell
py --version
git --version
docker --version
docker compose version
```

## Configuration

1. Create your local environment file by copying the template:

``` powershell
Copy-Item .env.example .env
```

2. Open `.env` and replace every placeholder with your own values.
3. Never commit `.env`, API keys, database passwords, JWT secrets, or
    password hashes.

The application configuration includes:

  -----------------------------------------------------------------------
  Variable Purpose
  ----------------------------------- -----------------------------------
  `NVIDIA_API_KEY` LLM provider API key

  `NVIDIA_MODEL` Configured model name

  `NVIDIA_BASE_URL` OpenAI-compatible provider base URL

  `HF_TOKEN` Hugging Face token, if needed

  `POSTGRES_DB` PostgreSQL database name

  `POSTGRES_USER` PostgreSQL application user

  `POSTGRES_PASSWORD` PostgreSQL password

  `DATABASE_URL` Application database connection
                                      string

  `QDRANT_URL` Qdrant URL

  `QDRANT_API_KEY` Qdrant API key, if configured

  `JWT_SECRET` JWT signing secret (at least 32
                                      characters)

  `ACCESS_TOKEN_MINUTES` Access-token lifetime

  `ADMIN_USERNAME` / Admin login configuration
  `ADMIN_PASSWORD_HASH`               

  `ANALYST_USERNAME` / Analyst login configuration
  `ANALYST_PASSWORD_HASH`             

  `VIEWER_USERNAME` / Viewer login configuration
  `VIEWER_PASSWORD_HASH`              

  `PGADMIN_DEFAULT_EMAIL` Local pgAdmin login

  `PGADMIN_DEFAULT_PASSWORD` Local pgAdmin password
  -----------------------------------------------------------------------

**Docker networking note:** Inside the Compose network, the API connects
to PostgreSQL using the service hostname `postgres` and to Qdrant using
`http://qdrant:6333`. The host-side Qdrant address in the supplied
Compose file is `http://localhost:6333`. Keep the values consistent with
the environment in which the application is running.

The supplied `.env.example` should contain placeholders only. Before
first startup, check that its Qdrant port and URL have no accidental
whitespace and match the Compose port mapping. Do not put real
credentials in this template.

## Run locally with Docker Compose

From the repository root:

Start the services
```
docker compose start
```

``` powershell
docker compose up -d --build
```

Check service status:

``` powershell
docker compose ps
```

Follow API logs:

``` powershell
docker compose logs -f api
```

Stop the services:

``` powershell
docker compose down
```

The Compose configuration defines persistent named volumes for
PostgreSQL, Qdrant, and pgAdmin. `docker compose down` preserves named
volumes. **Do not use `docker compose down -v` unless you intentionally
want to delete the persisted database and vector-store data.**

The development override bind-mounts `src/` and `frontend/` into the API
container. Restart the API after Python source changes if they are not
picked up automatically:

``` powershell
docker compose restart api
```

Refresh the browser after frontend changes. Rebuild the image after
Dockerfile or dependency changes:

``` powershell
docker compose up -d --build api
```

## Access the services

  Service Local URL
  -------------------------------- ------------------------------
  FastAPI application / frontend http://localhost:8000
  API health http://localhost:8000/health
  FastAPI OpenAPI docs http://localhost:8000/docs
  Qdrant (local host port) http://localhost:6333
  pgAdmin http://localhost:5050

PostgreSQL is exposed on `127.0.0.1:5432` in the supplied Compose file.
These host bindings are intended for local development, not direct
public exposure.

## Authentication and roles

The configured roles are:

  -----------------------------------------------------------------------
  Role Intended access
  ----------------------------------- -----------------------------------
  Admin Chat, document analysis, view
                                      approvals, approve/reject requests

  Analyst Chat, document analysis, view
                                      approvals; cannot approve/reject

  Viewer Read-only access; cannot create
                                      conversations or make approval
                                      decisions
  -----------------------------------------------------------------------

Usernames and password hashes are configured through `.env`. The project
uses JWT authentication and a 60-minute token lifetime in the tested
configuration.

Generate password hashes using the project's password-hash script if it
is present:

``` powershell
py scripts/generate_password_hash.py
```

If the script's arguments or prompts differ in your current version,
run:

``` powershell
py scripts/generate_password_hash.py --help
```

Do not store plaintext passwords in source control.

## API health check

``` powershell
Invoke-RestMethod http://localhost:8000/health
```

The expected response is a healthy service status. The exact JSON fields
may change as monitoring is extended.

## Run tests

Activate the project's Python 3.11 virtual environment, then run:

``` powershell
py -m pytest tests/ -v
```

Compile the API and agent resumption modules:

``` powershell
py -m py_compile src\api\main.py
py -m py_compile src\agent\agent_resumption.py
```

If your virtual environment uses a different Python launcher, activate
it and use `python -m pytest` / `python -m py_compile`.

## Verification and test results

The following results were recorded during the development verification
performed on 8 December 2026.

### Automated tests

``` text
5 passed
```

One Starlette/AnyIO deprecation warning was reported; it did not fail the test suite.

### Authentication and RBAC checks

- Admin, Analyst, and Viewer logins were tested.
- The authenticated identity endpoint returned the configured username and role.
- Viewer conversation creation was denied with HTTP 403.
- Analyst approval decisions were denied with HTTP 403.
- Admin approval decisions were permitted.

### Docker and persistence checks

- API, PostgreSQL, Qdrant, and pgAdmin containers were running.
- FastAPI health endpoint returned healthy.
- PostgreSQL accepted connections and contained the application tables.
- The API container connected to PostgreSQL.
- Qdrant collection `enterprise_ai_chunks` was green.
- Qdrant vector size: 384; distance: Cosine; recorded point count: 163.
- The collection and point count remained available after a Qdrant restart.
- pgAdmin was accessible.

### End-to-end approval and agent resumption

A fictional employee profile (`EMP-FINAL-001`) was submitted by an
Analyst, approved by an Admin, and processed after agent resumption.

Recorded checks: - Approval requested and granted. - Approved
`skill_extraction` tool executed. - Agent resumed and completed. -
Assistant response saved to PostgreSQL. - Output validation passed. -
Audit trail contained `APPROVAL_REQUESTED`, `APPROVAL_GRANTED`,
`APPROVAL_EXECUTED`, and `AGENT_RESUMED_COMPLETED`.

The successful verification used conversation ID
`4ee576c0-ec6c-44bb-9a03-68575fc51b07` and approval ID
`07811e12-fb20-48db-9a01-d284a4d5b2d6`. The assistant response was
stored as message ID `106`, with metadata indicating
`status: COMPLETED`, `output_validation: PASSED`, and
`resumed_after_approval: true`.

During testing, an agent-resumption call was corrected to pass the
required `reason_fn` argument to `run_agent()`. A fresh approval
workflow completed successfully after that correction.

## Security and data handling

- Keep `.env` and all real credentials out of Git.
- Commit `.env.example` only after checking that it contains
    placeholders, not real values.
- Do not commit private customer, employee, or business records.
- Do not commit generated model binaries, checkpoints, or private
    artifacts unless they are explicitly required and safe to publish.
- Review `.gitignore` before every initial commit.
- The supplied Compose file binds PostgreSQL, Qdrant, and pgAdmin to
    localhost; do not change these to public interfaces without a
    deployment security review.
- Rotate credentials that may have been exposed during development.

## Troubleshooting

### Check containers

``` powershell
docker compose ps
```

### View API logs

``` powershell
docker compose logs --tail=200 api
```

### Restart API

``` powershell
docker compose restart api
```

### Check PostgreSQL readiness

``` powershell
docker exec enterprise-ai-postgres pg_isready -U enterprise_user -d enterprise_ai
```

### Check Qdrant

Open http://localhost:6333 or inspect the Qdrant container logs:

``` powershell
docker compose logs --tail=100 qdrant
```