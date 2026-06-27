from pydantic import BaseModel
from qdrant_client import models
from src.core.clients import get_qdrant_client
from typing import List
from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

class Header(BaseModel):
    header_path: str
    point_id: str


def paper_exists(paper_arxiv_id: str) -> bool:
    logger.debug(f"Checking if paper {paper_arxiv_id} exists in the database")
    client = get_qdrant_client()
    results, _ = client.scroll(
        collection_name=settings.db.collection_name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="paper_arxiv_id",
                    match=models.MatchValue(value=paper_arxiv_id)
                )
            ]
        ),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return len(results) > 0


def get_headings(paper_arxiv_id):
    if not paper_exists(paper_arxiv_id):
        logger.error(f"Paper {paper_arxiv_id} does not exist in the database.")
        return None
    logger.debug(f"Getting headings for paper {paper_arxiv_id}")
    offset = None
    headers = []
    paper_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="paper_arxiv_id", match=models.MatchValue(value=paper_arxiv_id)
            )
        ]
    )
    vclient = get_qdrant_client()
    while True:
        # Scroll to retrieve points in batches
        points, offset = vclient.scroll(
            collection_name=settings.db.collection_name,
            limit=100,
            with_payload=True,
            with_vectors=False,
            scroll_filter=paper_filter,
            offset=offset,
        )
        for point in points:
            header_path = point.payload.get("header_path")
            if header_path:
                headers.append(
                    Header(
                        header_path=header_path,
                        point_id=point.id,
                    )
                )

        if offset is None:
            break

    return headers


def get_unique_heading(headings: List[Header]) -> List[str]:
    logger.debug("Getting unique headings")
    unique_headings = []
    for h in headings:
        if h.header_path not in unique_headings:
            unique_headings.append(h.header_path)
    return unique_headings


def format_heading(headings: List[str]) -> List[str]:
    logger.debug("Formatting headings")
    output = ""
    for index in range(len(headings)):
        output += f"{index}" + " -> " + headings[index] + "\n"
    return output
