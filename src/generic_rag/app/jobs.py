import asyncio
import base64
import dataclasses
import enum
import functools
import gzip
import logging
import pickle
import signal
from abc import ABC, abstractmethod
from asyncio import CancelledError
from collections.abc import AsyncGenerator, Coroutine
from contextlib import AsyncExitStack, suppress
from enum import StrEnum
from http import HTTPMethod
from types import FrameType
from typing import Annotated, Literal, overload
from urllib.parse import urljoin

import asyncpg
from aidial_sdk.exceptions import InvalidRequestError
from aiohttp import ClientSession, ClientTimeout
from aiohttp_sse_client.client import EventSource
from async_lru import alru_cache
from fastapi import APIRouter, Depends, FastAPI, Path, Request
from fastapi.params import Form
from fastapi.sse import EventSourceResponse, ServerSentEvent
from injection import afind_instance, inject, singleton
from injection.ext.fastapi import Inject
from pgqueuer import Job, PgQueuer, Queries
from pgqueuer.adapters.drivers.asyncpg import AsyncpgPoolDriver
from pgqueuer.adapters.tracing.opentelemetry import OpenTelemetryTracing
from pgqueuer.adapters.web import create_web_router
from pgqueuer.core.executors import (
    DatabaseRetryEntrypointExecutor,
    EntrypointExecutor,
    EntrypointExecutorParameters,
)
from pgqueuer.domain.errors import DuplicateJobError
from pgqueuer.domain.models import Context
from pgqueuer.ports.tracing import set_tracing_class
from pydantic import BaseModel
from tblib import pickling_support
from tblib.decorators import reraise

from generic_rag.app.settings import ApplicationSettings
from generic_rag.scope import ChannelBindings
from generic_rag.utils.generics import resolve_generic_arg

logger = logging.getLogger(__name__)

set_tracing_class(OpenTelemetryTracing())


class JobPayload(BaseModel):
    application_id: str


class JobRunner[T: JobPayload](ABC):
    """Base class for Job Runner implementations."""

    _payload: T

    @inject
    def __init__(
        self,
        job: Job,
        *,
        settings: ApplicationSettings = NotImplemented,
        client_session: ClientSession = NotImplemented,
    ):
        self._client_session = client_session

        if not settings.dial_api_key:
            raise ValueError("DIAL api-key is not set")

        payload_type = resolve_generic_arg(self, JobRunner, 0)

        if not (payload_type and isinstance(payload_type, type) and issubclass(payload_type, JobPayload)):
            raise ValueError("job payload type is incorrect")
        if not job.payload:
            raise ValueError("payload cannot be empty!")

        self._payload = payload_type.model_validate_json(job.payload)
        self._application_route_url = urljoin(
            settings.dial_url.encoded_string(), f"/v1/deployments/{self._payload.application_id}/route"
        )
        self._headers = {"api-key": settings.dial_api_key.get_secret_value()}

    async def _event_stream_helper(self, url: str, method: HTTPMethod, **kwargs):
        """
        Perform a request to a Job execution endpoint which should return
        `text/event-stream` for long-running operations, and yield received events.

        :param url: specifies the URL to which to connect
        :param method: an HTTP method to use
        :param kwargs: keyword arguments to pass to underlying EventSource instance
        """

        def _raise_stop_async_iteration():
            raise StopAsyncIteration

        async with EventSource(
            url,
            option={"method": method.value},
            session=self._client_session,
            headers=self._headers,
            # by default, ClientSession uses total timeout of 5 minutes, and if the operation
            # takes longer it will raise TimeoutError; EventSource would automatically reconnect
            # in such cases, but in case of DIAL application route the per-request api-key will
            # immediately become invalid causing the whole operation to fail,
            # so here we disable total timeout to allow the stream to run indefinitely
            timeout=ClientTimeout(total=None, sock_connect=30, sock_read=30),
            # prevent reconnection attempt if the server closes the connection
            on_error=_raise_stop_async_iteration,
            **kwargs,
        ) as event_source:
            async for event in event_source:
                if event.type == "exception":
                    exc = pickle.loads(
                        gzip.decompress(
                            base64.b64decode(event.data),
                        )
                    )
                    logger.warning(f"Got exception from server: {exc}")
                    reraise(type(exc), exc, exc.__traceback__)

                yield event

    @abstractmethod
    async def run(self, context: Context): ...


async def run_as_event_stream(coro: Coroutine, request: Request) -> AsyncGenerator[ServerSentEvent]:
    """
    Run given coroutine as a task and yield its result,
    exception (if any) and heartbeat messages as Server Sent Events (SSE).

    :param coro: the target Coroutine object
    :param request: the instance of incoming request
    """
    task = asyncio.create_task(coro)
    try:
        while not task.done():
            yield ServerSentEvent(comment="heartbeat")
            with suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=10)
            if await request.is_disconnected():
                break
        yield ServerSentEvent(event="message", data=task.result())
    except Exception as e:
        pickling_support.install(e)
        yield ServerSentEvent(
            event="exception",
            raw_data=base64.b64encode(
                gzip.compress(
                    pickle.dumps(e),
                ),
            ).decode(),
        )
    finally:
        if task.cancel():
            with suppress(CancelledError):
                await task


def create_jobs_router() -> APIRouter:
    """Build APIRouter with endpoints called by jobs to perform required actions."""
    from generic_rag.services.facade_service import FacadeService  # noqa: PLC0415

    _router = APIRouter()

    @_router.post("/documents/{id}/reindex", response_class=EventSourceResponse)
    async def _document_reindex(
        request: Request,
        document_id: Annotated[int, Path(alias="id")],
        index_names: Annotated[set[str], Form(alias="index", default_factory=set)],
        force: Annotated[bool, Form()] = False,
        facade_service: Inject[FacadeService] = NotImplemented,
    ):
        async for event in run_as_event_stream(
            facade_service.reindex_document(document_id, index_names or None, force, background=False),
            request,
        ):
            yield event

    @_router.post("/archive/create", response_class=EventSourceResponse)
    async def _channel_archive_create(request: Request, facade_service: Inject[FacadeService]):
        async for event in run_as_event_stream(
            facade_service.create_channel_export_archive(background=False), request
        ):
            yield event

    @_router.post("/archive/import", response_class=EventSourceResponse)
    async def run_channel_archive_import(
        url: Annotated[str, Form()], request: Request, facade_service: Inject[FacadeService]
    ):
        async for event in run_as_event_stream(facade_service.import_channel_archive(url), request):
            yield event

    return _router


class IndexDocumentJobPayload(JobPayload):
    document_id: int
    index_names: set[str] | None = None
    force: bool = False


class IndexDocumentJobRunner(JobRunner[IndexDocumentJobPayload]):
    async def run(self, context: Context):
        url = f"{self._application_route_url}/channel/jobs/documents/{self._payload.document_id}/reindex"
        data = []

        if self._payload.index_names:
            data.extend(("index", name) for name in self._payload.index_names)
        if self._payload.force:
            data.append(("force", "true"))

        logger.info(
            f"indexing document with id={self._payload.document_id} of '{self._payload.application_id}'"
        )

        async for event in self._event_stream_helper(url, HTTPMethod.POST, data=data):
            logger.info(f"received event: {event}")

        logger.info("done")


class CreateChannelArchiveJobPayload(JobPayload): ...


class CreateChannelArchiveJobRunner(JobRunner[CreateChannelArchiveJobPayload]):
    async def run(self, context: Context):
        request_url = f"{self._application_route_url}/channel/jobs/archive/create"

        with context.cancellation:
            async for event in self._event_stream_helper(request_url, HTTPMethod.POST):
                logger.info(f"received event: {event}")

            logger.info("done")


class ImportChannelArchiveJobPayload(JobPayload):
    archive_url: str


class ImportChannelArchiveJobRunner(JobRunner[ImportChannelArchiveJobPayload]):
    async def run(self, context: Context):
        request_url = f"{self._application_route_url}/channel/jobs/archive/import"

        with context.cancellation:
            async for event in self._event_stream_helper(
                request_url, HTTPMethod.POST, data={"url": self._payload.archive_url}
            ):
                logger.info(f"received event: {event}")

            logger.info("done")


@enum.unique
class EntrypointName(StrEnum):
    reindex_document = "document.reindex"
    create_channel_archive = "channel.archive.create"
    import_channel_archive = "channel.archive.import"


@overload
async def enqueue_job(
    entrypoint: Literal[EntrypointName.reindex_document],
    payload: IndexDocumentJobPayload,
    *,
    dedupe_key: str | None = None,
): ...


@overload
async def enqueue_job(
    entrypoint: Literal[EntrypointName.create_channel_archive],
    payload: CreateChannelArchiveJobPayload,
    *,
    dedupe_key: str | None = None,
): ...


@overload
async def enqueue_job(
    entrypoint: Literal[EntrypointName.import_channel_archive],
    payload: ImportChannelArchiveJobPayload,
    *,
    dedupe_key: str | None = None,
): ...


async def enqueue_job[T: JobPayload](
    entrypoint: EntrypointName, payload: T, *, dedupe_key: str | None = None
) -> bool:
    """
    Run given background job, if possible.

    :param entrypoint: name of the job entrypoint
    :param payload: the payload to pass to the job
    :param dedupe_key: optional key used to prevent duplicate jobs from entering the queue
    :return: `True` if the job was created, or `False` otherwise
    """
    if not await _check_application_access(payload.application_id):
        return False

    queries = await afind_instance(Queries)

    try:
        job_ids = await queries.enqueue(
            entrypoint,
            payload.model_dump_json().encode(),
            dedupe_key=dedupe_key,
        )
    except DuplicateJobError as e:
        logger.warning(f"{e!r}")
        raise InvalidRequestError(
            "Similar job was already created, please wait until it completes or cancel it."
        ) from e

    logger.info(f"Created jobs: {job_ids}")

    return True


@alru_cache(ttl=3600)
async def _check_application_access(application_id: str) -> bool:
    """Check if given application is accessible using global api-key."""
    settings = await afind_instance(ApplicationSettings)

    if not (application_id and settings.dial_api_key):
        return False

    client_session = await afind_instance(ClientSession)
    url = urljoin(
        settings.dial_url.encoded_string(), f"/v1/deployments/{application_id}/route/channel/config"
    )

    async with client_session.get(
        url, headers={"api-key": settings.dial_api_key.get_secret_value()}
    ) as response:
        return response.ok


def _executor_factory(params: EntrypointExecutorParameters) -> EntrypointExecutor:
    """
    Create executor for given entrypoint.

    Uses :class:`DatabaseRetryEntrypointExecutor` for actual job execution
    but wraps the entrypoint function with a decorator which converts CancelledError
    into RuntimeError, so that if the job execution was terminated (this might happen
    due timeout on a worker shutdown) it will be rescheduled for another execution
    attempt by :class:`DatabaseRetryEntrypointExecutor`.
    """

    @functools.wraps(params.func)
    async def wrapper(*args, **kwargs):
        try:
            return await params.func(*args, **kwargs)
        except CancelledError as e:
            raise RuntimeError(f"Unexpected cancellation: {str(e)}") from e

    return DatabaseRetryEntrypointExecutor(dataclasses.replace(params, func=wrapper), max_attempts=3)


class ResilientAsyncpgPoolDriver(AsyncpgPoolDriver):
    async def __aexit__(self, *_: object) -> None:
        async with self._lock:
            connection, self._listener_connection = self._listener_connection, None
            if connection is None:
                return

            try:
                await connection.reset()
            except Exception as e:
                logger.warning(f"Failed to reset listener connection: {e!r}")
            finally:
                # no-op if the connection was already released back to the pool
                await self._pool.release(connection)


@singleton
async def pgqueuer_factory(asyncpg_pool: asyncpg.Pool) -> PgQueuer:
    pgq = PgQueuer(connection=ResilientAsyncpgPoolDriver(asyncpg_pool))

    @pgq.entrypoint(EntrypointName.reindex_document, executor_factory=_executor_factory, concurrency_limit=2)
    async def index_document_entrypoint(job: Job, context: Context):
        await IndexDocumentJobRunner(job).run(context)

    @pgq.entrypoint(
        EntrypointName.create_channel_archive, executor_factory=_executor_factory, concurrency_limit=1
    )
    async def create_channel_archive_entrypoint(job: Job, context: Context):
        await CreateChannelArchiveJobRunner(job).run(context)

    @pgq.entrypoint(
        EntrypointName.import_channel_archive, executor_factory=_executor_factory, concurrency_limit=1
    )
    async def import_channel_archive_entrypoint(job: Job, context: Context):
        await ImportChannelArchiveJobRunner(job).run(context)

    return pgq


@singleton
def queries_factory(pgq: PgQueuer) -> Queries:
    return Queries(pgq.connection)


_WORKER_RESTART_MAX_DELAY = 60.0
_WORKER_STABLE_RUN_DURATION = 60.0


@inject
async def _worker_main(stop_event: asyncio.Event, pgq: PgQueuer = NotImplemented):
    loop = asyncio.get_running_loop()
    failures = 0
    started_at = loop.time()

    async def _run(delay: float):
        nonlocal started_at

        if delay:
            await asyncio.sleep(delay)
        pgq.shutdown.clear()
        started_at = loop.time()
        await pgq.run(shutdown_on_listener_failure=True)

    def _on_task_done(task: asyncio.Task):
        nonlocal worker_task, failures

        if task.cancelled():
            return

        logger.info("Worker task finished unexpectedly")
        if exc := task.exception():
            logger.warning(f"{exc}", exc_info=exc)

        failures = 0 if loop.time() - started_at >= _WORKER_STABLE_RUN_DURATION else failures + 1
        delay = min(2.0 ** (failures - 1), _WORKER_RESTART_MAX_DELAY) if failures else 0.0

        logger.info(f"Recreating worker task in {delay:.0f}s")
        worker_task = asyncio.create_task(_run(delay))
        worker_task.add_done_callback(_on_task_done)

    worker_task = asyncio.create_task(_run(0.0))
    worker_task.add_done_callback(_on_task_done)

    logger.info("Worker started")

    try:
        while not stop_event.is_set():
            with suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), 30)
    finally:
        logger.info("Stopping worker")
        if worker_task.cancel():
            with suppress(CancelledError, TimeoutError):
                await asyncio.wait_for(worker_task, 15)
        logger.info("Worker finished")


@inject
async def run_worker(exit_stack: AsyncExitStack = NotImplemented):
    stop_event = asyncio.Event()

    def _stop_worker(sig: int, frame: FrameType | None):
        stop_event.set()
        for sig_, handler in original_handlers.items():
            signal.signal(sig_, handler)
        signal.raise_signal(sig)

    original_handlers = {
        sig: signal.signal(sig, _stop_worker)
        for sig in {
            signal.SIGINT,
            signal.SIGTERM,
        }
    }

    exit_stack.push_async_callback(
        functools.partial(
            asyncio.wait_for,
            asyncio.create_task(_worker_main(stop_event)),
            None,
        )
    )


@inject
async def setup_jobs(app: FastAPI, queries: Queries = NotImplemented):
    await queries.upgrade()
    app.state.pgq_queries = queries
    app.include_router(
        create_jobs_router(),
        prefix="/channel/jobs",
        dependencies=[Depends(ChannelBindings.fastapi_auth_dep)],
    )
    app.include_router(
        create_web_router(include_sse=False),
        prefix="/dashboard",
    )

    await run_worker()
