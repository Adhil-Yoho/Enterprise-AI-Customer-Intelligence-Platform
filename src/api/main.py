import json
import logging
import tempfile
import time
from pathlib import Path
from uuid import UUID, uuid4
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    Depends,
    Request,
)
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from src.document_analysis.document_loader import load_document
from src.document_analysis.document_analyzer import analyze_document
from src.document_analysis.schemas import CandidateDocumentAnalysis
from src.agent.conversation_runner import (
    run_conversation,
    resume_approved_conversation,
)
from src.database.conversation_manager import ConversationManager
from src.approval.approval_manager import ApprovalManager
from src.api.auth import (
    LoginRequest,
    TokenResponse,
    authenticate_user,
    create_access_token,
    get_current_user,
    require_roles,
)
from src.observability.logging_config import (
    configure_logging,
    get_logger,
    request_id_context,
)


configure_logging()

logger = get_logger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".txt"}


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": (
        "camera=(), microphone=(), geolocation=()"
    ),
}


limiter = Limiter(key_func=get_remote_address)


app = FastAPI(
    title="Enterprise AI Platform API",
    description=(
        "Enterprise AI platform providing document analysis, "
        "conversational agents, and human approval workflows."
    ),
    version="2.0.0",
)

app.state.limiter = limiter

app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)


if not FRONTEND_DIR.is_dir():
    raise RuntimeError(
        f"Frontend directory does not exist: {FRONTEND_DIR}"
    )

app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static",
)


@app.middleware("http")
async def request_monitoring_middleware(
    request: Request,
    call_next,
):
    request_id = str(uuid4())
    request.state.request_id = request_id

    context_token = request_id_context.set(request_id)
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2,
        )

        response.headers["X-Request-ID"] = request_id

        for header_name, header_value in SECURITY_HEADERS.items():
            response.headers[header_name] = header_value

        logger.info(
            "HTTP request completed",
            extra={
                "event": "HTTP_REQUEST_COMPLETED",
                "details": {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                },
            },
        )

        return response

    except Exception:
        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2,
        )

        logger.exception(
            "Unhandled exception during HTTP request",
            extra={
                "event": "HTTP_REQUEST_EXCEPTION",
                "details": {
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": duration_ms,
                },
            },
        )

        raise

    finally:
        request_id_context.reset(context_token)


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )

    logger.error(
        "Unhandled application exception",
        exc_info=(type(exc), exc, exc.__traceback__),
        extra={
            "event": "APPLICATION_EXCEPTION",
            "details": {
                "method": request.method,
                "path": request.url.path,
                "request_id": request_id,
            },
        },
    )

    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected internal server error occurred.",
            "request_id": request_id,
        },
        headers={
            "X-Request-ID": request_id,
            **SECURITY_HEADERS,
        },
    )


@app.get("/", include_in_schema=False)
async def frontend_home():
    index_file = FRONTEND_DIR / "index.html"

    if not index_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Frontend index.html was not found.",
        )

    return FileResponse(index_file)


class ConversationRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=5000,
    )

    conversation_id: UUID | None = None

    max_steps: int = Field(
        default=15,
        ge=1,
        le=30,
    )


class ApprovalDecisionRequest(BaseModel):
    approved: bool

    decided_by: str | None = Field(
        default=None,
        max_length=100,
    )

    decision_reason: str | None = Field(
        default=None,
        max_length=1000,
    )

    max_steps: int = Field(
        default=15,
        ge=1,
        le=30,
    )


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "enterprise-ai-platform-api",
        "version": "2.0.0",
        "monitoring": {
            "structured_logging": "enabled",
            "request_id_tracking": "enabled",
            "request_logging": "enabled",
        },
    }


@app.post(
    "/api/v1/auth/login",
    response_model=TokenResponse,
)
@limiter.limit("5/minute")
async def login(
    request: Request,
    payload: LoginRequest,
):
    user = authenticate_user(
        payload.username,
        payload.password,
    )

    if user is None:
        logger.warning(
            "Authentication failed",
            extra={
                "event": "AUTHENTICATION_FAILED",
            },
        )

        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    logger.info(
        "User authenticated successfully",
        extra={
            "event": "AUTHENTICATION_SUCCESS",
            "details": {
                "username": user["username"],
                "role": user["role"],
            },
        },
    )

    return TokenResponse(
        access_token=create_access_token(user),
        role=user["role"],
        username=user["username"],
    )


@app.get("/api/v1/auth/me")
async def current_user(
    user: dict = Depends(get_current_user),
):
    return user


@app.post("/api/v1/conversations")
@limiter.limit("20/minute")
async def create_or_continue_conversation(
    request: Request,
    payload: ConversationRequest,
    user: dict = Depends(require_roles("admin", "analyst")),
):
    try:
        result = await run_in_threadpool(
            run_conversation,
            payload.message,
            payload.conversation_id,
            payload.max_steps,
        )

        return jsonable_encoder(result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Conversation execution failed",
            extra={
                "event": "CONVERSATION_EXECUTION_FAILED",
            },
        )

        raise HTTPException(
            status_code=503,
            detail="Conversation service is temporarily unavailable.",
        ) from exc


@app.get("/api/v1/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: UUID,
    user: dict = Depends(
        require_roles("admin", "analyst", "viewer")
    ),
):
    try:
        manager = ConversationManager()

        conversation = await run_in_threadpool(
            manager.get_conversation,
            conversation_id,
        )

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        history = await run_in_threadpool(
            manager.get_history,
            conversation_id,
        )

        return jsonable_encoder({
            "conversation": conversation,
            "messages": history,
        })

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Failed to retrieve conversation",
            extra={
                "event": "CONVERSATION_RETRIEVAL_FAILED",
            },
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve conversation.",
        ) from exc


@app.get("/api/v1/approvals/pending")
async def get_pending_approvals(
    conversation_id: UUID | None = None,
    user: dict = Depends(
        require_roles("admin", "analyst", "viewer")
    ),
):
    try:
        manager = ApprovalManager()

        approvals = await run_in_threadpool(
            manager.list_pending,
            conversation_id,
        )

        return jsonable_encoder({
            "count": len(approvals),
            "approvals": approvals,
        })

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Failed to retrieve pending approvals",
            extra={
                "event": "APPROVAL_RETRIEVAL_FAILED",
            },
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve pending approvals.",
        ) from exc


@app.post("/api/v1/approvals/{approval_id}/decision")
@limiter.limit("10/minute")
async def decide_approval(
    request: Request,
    approval_id: UUID,
    payload: ApprovalDecisionRequest,
    user: dict = Depends(require_roles("admin")),
):
    try:
        result = await run_in_threadpool(
            resume_approved_conversation,
            str(approval_id),
            user["username"],
            payload.decision_reason,
            payload.approved,
            payload.max_steps,
        )

        logger.info(
            "Approval decision processed",
            extra={
                "event": "APPROVAL_DECISION_PROCESSED",
                "details": {
                    "approval_id": str(approval_id),
                    "approved": payload.approved,
                    "decided_by": user["username"],
                },
            },
        )

        return jsonable_encoder(result)

    except ValueError as exc:
        message = str(exc)

        if "not found" in message.lower():
            status_code = 404

        elif (
            "already been decided" in message.lower()
            or "cannot be claimed" in message.lower()
            or "expired" in message.lower()
            or "no longer pending" in message.lower()
        ):
            status_code = 409

        else:
            status_code = 400

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc

    except Exception as exc:
        logger.exception(
            "Approval decision or resumption failed",
            extra={
                "event": "APPROVAL_DECISION_FAILED",
                "details": {
                    "approval_id": str(approval_id),
                },
            },
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to process the approval decision.",
        ) from exc


def parse_job_criteria(
    raw_criteria: str | None,
) -> list[str] | None:

    if raw_criteria is None or not raw_criteria.strip():
        return None

    try:
        criteria = json.loads(raw_criteria)

    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="job_criteria must contain valid JSON",
        ) from exc

    if not isinstance(criteria, list):
        raise HTTPException(
            status_code=400,
            detail="job_criteria must be a JSON list of strings",
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in criteria
    ):
        raise HTTPException(
            status_code=400,
            detail="Every job criterion must be a non-empty string",
        )

    return [
        item.strip()
        for item in criteria
    ]


@app.post(
    "/analyze/document",
    response_model=CandidateDocumentAnalysis,
)
@limiter.limit("5/minute")
async def analyze_uploaded_document(
    request: Request,
    file: UploadFile = File(...),
    job_criteria: str | None = Form(default=None),
    user: dict = Depends(require_roles("admin", "analyst")),
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must have a filename",
        )

    safe_filename = Path(
        file.filename.replace("\\", "/")
    ).name

    extension = Path(safe_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported",
        )

    contents = await file.read(MAX_UPLOAD_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded document is empty",
        )

    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MB",
        )

    if (
        extension == ".pdf"
        and not contents.startswith(b"%PDF-")
    ):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not have a valid PDF signature",
        )

    criteria = parse_job_criteria(job_criteria)

    logger.info(
        "Document upload received",
        extra={
            "event": "DOCUMENT_UPLOAD_RECEIVED",
            "details": {
                "filename": safe_filename,
                "size_bytes": len(contents),
            },
        },
    )

    # Temporary file processing
    with tempfile.TemporaryDirectory() as temp_directory:
        temp_path = Path(temp_directory) / safe_filename
        temp_path.write_bytes(contents)

        try:
            document = load_document(temp_path)

        except (ValueError, FileNotFoundError) as exc:
            logger.warning(
                "Document extraction rejected",
                extra={
                    "event": "DOCUMENT_EXTRACTION_REJECTED",
                },
            )

            raise HTTPException(
                status_code=400,
                detail="Unable to extract the uploaded document.",
            ) from exc

        except Exception as exc:
            logger.exception(
                "Unexpected document extraction error",
                extra={
                    "event": "DOCUMENT_EXTRACTION_FAILED",
                },
            )

            raise HTTPException(
                status_code=400,
                detail="Unable to extract the uploaded document.",
            ) from exc

        logger.info(
            "Document extraction completed",
            extra={
                "event": "DOCUMENT_EXTRACTION_COMPLETED",
                "details": {
                    "total_characters": document.total_characters,
                    "page_count": len(document.pages),
                },
            },
        )

        try:
            analysis = await run_in_threadpool(
                analyze_document,
                document,
                criteria,
            )

        except ValueError as exc:
            logger.exception(
                "Document analysis validation failed",
                extra={
                    "event": "DOCUMENT_ANALYSIS_VALIDATION_FAILED",
                },
            )

            raise HTTPException(
                status_code=502,
                detail=(
                    "The document-analysis service returned "
                    "an invalid or unprocessable result."
                ),
            ) from exc

        except Exception as exc:
            logger.exception(
                "Document analysis service failed",
                extra={
                    "event": "DOCUMENT_ANALYSIS_FAILED",
                },
            )

            raise HTTPException(
                status_code=502,
                detail="The document-analysis service is unavailable.",
            ) from exc

    logger.info(
        "Document analysis completed successfully",
        extra={
            "event": "DOCUMENT_ANALYSIS_COMPLETED",
            "details": {
                "filename": safe_filename,
            },
        },
    )

    return analysis
