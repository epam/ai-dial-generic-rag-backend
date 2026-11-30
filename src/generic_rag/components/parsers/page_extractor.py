import asyncio
import io
import logging
from collections.abc import AsyncGenerator, AsyncIterable
from functools import cached_property

import pdfplumber
from pdfplumber.page import Page
from PIL.Image import Image
from pydantic import Field

from generic_rag.types import (
    AnyChunk,
    ChunkMetadata,
    Document,
    DocumentParser,
    DocumentParserConfig,
    ImageChunk,
    ImageType,
)
from generic_rag.utils.profile import log_execution_time

logger = logging.getLogger(__name__)


class PageExtractorConfig(DocumentParserConfig):
    image_size: int = Field(
        default=1536,
        description="maximum size of extracted image",
    )
    antialias: bool = Field(
        default=False,
        description="whether to use anti-aliasing of image",
    )


class PageExtractor(DocumentParser[PageExtractorConfig]):
    """Extracts pages of PDF documents as image chunks."""

    @cached_property
    def supported_mime_types(self) -> frozenset[str]:
        return frozenset({"application/pdf"})

    def _extract_chunks(self, document: Document) -> AsyncIterable[AnyChunk]:
        return self._extract_chunks_gen(document)

    @log_execution_time(logger)
    async def _extract_chunks_gen(self, document: Document) -> AsyncGenerator[ImageChunk]:
        assert document.mime_type in self.supported_mime_types

        with await asyncio.to_thread(pdfplumber.open, io.BytesIO(await document.get_content())) as pdf:
            for page_number, page in enumerate(await asyncio.to_thread(lambda: pdf.pages), start=1):
                logger.info(f"processing page {page_number}...")

                image = self._get_page_image(page)

                with io.BytesIO() as fp:
                    image.save(fp, format="png")
                    image_content = fp.getvalue()

                yield ImageChunk(
                    document_id=document.id,
                    chunk_id=page_number,
                    image_type=ImageType.page,
                    mime_type="image/png",
                    content=image_content,
                    metadata=ChunkMetadata(page_number=page_number),
                )

    def _get_page_image(self, page: Page) -> Image:
        width = height = None
        if page.width > page.height:
            width = self.config.image_size
        else:
            height = self.config.image_size
        return page.to_image(
            width=width,
            height=height,
            antialias=self.config.antialias,
        ).original
