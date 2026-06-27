from pydantic import BaseModel, Field
from markdown_it import MarkdownIt
from pydantic import BaseModel
from typing import List
import tiktoken
import re
from collections import Counter
from src.core.logger import get_logger
import logging

logger = get_logger(__name__)

# FIXME: Use the appropriate tokenizer based on the LLM model
tokenizer = tiktoken.get_encoding("o200k_harmony")
def count_token(text: str) -> int:
    return len(tokenizer.encode_ordinary(text))


class Section(BaseModel):
    level: int
    title: str
    content: str
    header_path: list[str] = Field(default_factory=list)

    def boundary_ancestor(self, boundary_level: int) -> str:
        """
        Title of the ancestor (or self) at `boundary_level`.
        """
        if len(self.header_path) >= boundary_level:
            return self.header_path[boundary_level - 1]
        return self.header_path[-1]

    @property
    def full_text(self) -> str:
        heading_md = "#" * self.level + " " + self.title
        if self.content.strip():
            return f"{heading_md}\n{self.content}"
        return heading_md


class Chunk(BaseModel):
    sections: List[Section] = Field(default_factory=list)
    chunk_id: int | None = None

    @property
    def token_count(self) -> int:
        return count_token(self.raw_text)

    @property
    def raw_text(self) -> str:
        return "\n".join(s.full_text for s in self.sections)
    
    @property
    def header_path_display(self) -> str:
        seen = []
        for s in self.sections:
            for h in s.header_path:
                if h not in seen:
                    seen.append(h)
        return " > ".join(seen)
    
    def add_section(self, section: Section):
        self.sections.append(section)

# TODO: Put these functions into a class
def parse_header_tree(markdown_text: str) -> list[Section]:
    """
    Tokenize with markdown-it-py and build a flat list of Sections.
    Each Section captures its own heading + the raw markdown lines until
    the next heading of ANY level. header_path tracks the ancestry chain.
    """
    md = MarkdownIt()
    tokens = md.parse(markdown_text)
    lines = markdown_text.split("\n")

    # Collect (level, title, start_line) for every heading
    headings = []
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open":
            level = int(tok.tag[1])  # 'h1' -> 1
            # the next token is 'inline' containing the heading text
            title_tok = tokens[i + 1]
            title = title_tok.content.strip()
            start_line = tok.map[0]  # 0-indexed line number where heading starts
            headings.append((level, title, start_line))

    if not headings:
        # no headings at all — whole doc is one section
        return [Section(level=1, title="(untitled)", content=markdown_text, header_path=["(untitled)"])]

    sections = []
    # ancestry stack: list of (level, title)
    stack = []

    for idx, (level, title, start_line) in enumerate(headings):
        # content runs from the line AFTER this heading's line to the line BEFORE the next heading (any level)
        content_start = start_line + 1
        content_end = headings[idx + 1][2] if idx + 1 < len(headings) else len(lines)
        content = "\n".join(lines[content_start:content_end]).strip("\n")

        # update ancestry stack: pop anything >= current level, then push current
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

        header_path = [t for _, t in stack]

        sections.append(Section(
            level=level,
            title=title,
            content=content,
            header_path=header_path,
        ))

    return sections


def split_text_in_half(text: str, delimiter: str = None) -> tuple[str, str]:
    """Splits a string roughly in half based on a delimiter, or by indices if None."""
    if not delimiter:
        mid = len(text) // 2
        return text[:mid], text[mid:]
    
    parts = text.split(delimiter)
    mid = len(parts) // 2

    joiner = delimiter
    first_half = joiner.join(parts[:mid])
    second_half = joiner.join(parts[mid:])
    
    if not first_half or not second_half:
        return split_text_in_half(text, delimiter=None)
        
    return first_half, second_half


def recursive_chunk_text(text: str, high_limit: int) -> List[str]:
    """Recursively splits text until all pieces are under the TOKEN_LIMIT."""
    
    # base Case
    if count_token(text) <= high_limit:
        return [text]
    
    if "\n\n" in text:
        t1, t2 = split_text_in_half(text, delimiter="\n\n")
    elif "\n" in text:
        t1, t2 = split_text_in_half(text, delimiter="\n")
    elif "." in text:
        t1, t2 = split_text_in_half(text, delimiter=".")
    else:
        t1, t2 = split_text_in_half(text, delimiter=None)

    return recursive_chunk_text(t1, high_limit) + recursive_chunk_text(t2, high_limit)


def is_special_chunk(text: str) -> bool:
    """Returns True if the text contains elements that shouldn't be blindly split."""
    
    # Check for Markdown Tables. Looks for the standard markdown table separator line: |---|---|
    if re.search(r'\|.*\|.*\n\|[-: ]+\|[-: ]+\|', text):
        return True
        
    # Looks for double dollar signs $$...$$ 
    if "$$" in text:
        return True
        
    # Looks for \begin{equation}, \begin{align}, \begin{table}, etc.
    if re.search(r'\\begin\{.*?\}', text):
        return True
        
    # Check for Code Blocks (Optional, but highly recommended)
    if "```" in text:
        return True
        
    return False


def detect_boundary_level(sections: list[Section]) -> int:
    """
    Find the shallowest heading level that appears more than once.
    That's the real topic-boundary level for this document.
    
    For papers: H1 is the title (appears once), H2 is the actual
    section structure (Introduction, Background, etc.) — so this
    returns 2.
    
    For a document with no repeated levels (single-section doc),
    falls back to 1.
    """
    level_counts = Counter(s.level for s in sections)
    for level in sorted(level_counts):
        if level_counts[level] > 1:
            return level
    return 1

def chunk_markdown_document(
    paper_file: str,
    chunk_size_low: int,
    chunk_size_high: int,
    chunk_hard_cap_limit: int,
) -> List[Chunk]:
    with open(paper_file) as f:
        text = f.read()

    logger.info("Chunking the document")
    
    sections = parse_header_tree(text)
    boundary_level = detect_boundary_level(sections)

    chunk = Chunk(sections=[])
    chunk_list: List[Chunk] = []

    # MAIN LOOP
    for section in sections:
        section_token_count = count_token(section.full_text)

        # BOUNDARY CONSTRAINT: never merge across H2 (or detected boundary level)
        # Must check before anything else — a boundary break always flushes,
        # regardless of whether the current chunk is full or not.
        if (chunk.sections and section.boundary_ancestor(boundary_level) != chunk.sections[-1].boundary_ancestor(boundary_level) and chunk.token_count > 0):
            chunk_list.append(chunk)
            logger.debug(f"Flushed at boundary '{chunk.sections[-1].boundary_ancestor(boundary_level)}': {chunk.token_count} tokens")
            chunk = Chunk(sections=[])

        # CONDITION 1: Adding this section busts the high limit
        if chunk.token_count + section_token_count > chunk_size_high:

            # A. Save the current accumulator chunk if it has data
            if chunk.token_count > 0:
                chunk_list.append(chunk)
                logger.debug(f"Saved accumulated chunk: {chunk.token_count} tokens")
                chunk = Chunk(sections=[])

            # B. Deal with the incoming section itself
            if section_token_count > chunk_size_high:

                # Oversized but special (table/formula/algorithm) — keep intact
                if is_special_chunk(section.full_text) and section_token_count <= chunk_hard_cap_limit:
                    special_chunk = Chunk(sections=[section])
                    chunk_list.append(special_chunk)
                    logger.debug(f"Saved SPECIAL oversized chunk: {special_chunk.token_count} tokens")

                # Oversized and not special — chop it up
                else:
                    logger.debug(f"Splitting oversized section: {section_token_count} tokens...")
                    for sub_text in recursive_chunk_text(text=section.full_text, high_limit=chunk_size_high):
                        new_section = Section(
                            level=section.level,
                            title=section.title,
                            content=sub_text,
                            header_path=section.header_path
                        )
                        chunk_list.append(Chunk(sections=[new_section]))
                        logger.debug(f"  -> Saved split chunk: {count_token(sub_text)} tokens")

            else:
                # Normal-size section, just didn't fit in the old chunk.
                chunk.add_section(section)

        # CONDITION 2: Accumulated enough — flush
        elif chunk.token_count + section_token_count >= chunk_size_low:
            chunk.add_section(section)
            chunk_list.append(chunk)
            logger.debug(f"Saved sweet-spot chunk: {chunk.token_count} tokens")
            chunk = Chunk(sections=[])

        # CONDITION 3: Still below low — keep accumulating
        else:
            chunk.add_section(section)

    # FINAL CLEANUP: save whatever is left in the open accumulator
    if chunk.token_count > 0:
        chunk_list.append(chunk)
        logger.debug(f"Saved final leftover chunk: {chunk.token_count} tokens")

    # TODO: We can set the id in the main loop, but since its too complicated, it gets bugy. Later on we should fix the main loop to has a more clear logic and remove this part
    for id, chunk in enumerate(chunk_list):
        chunk.chunk_id = id

    logger.debug(f"\nTotal chunks generated: {len(chunk_list)}")
    return chunk_list