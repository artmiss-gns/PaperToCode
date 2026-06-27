import httpx
import re
from pathlib import Path
from src.core.logger import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent if '__file__' in locals() else Path(".").resolve()
SAVE_DIR = PROJECT_ROOT / ".papers"

def fetch_paper(arxiv_id: str) -> Path | None:
    # Ensure the target directory exists safely
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    url = f'https://markxiv.org/abs/{arxiv_id}'
    output_path = SAVE_DIR / 'raw' / f'{arxiv_id}.md'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        logger.debug(f'Paper {arxiv_id} already exists at: {output_path.relative_to(PROJECT_ROOT)}')
        return output_path
        
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5'
    }
    
    with httpx.Client(http2=True, headers=headers) as client:
        try:
            response = client.get(url)
            if response.status_code == 200:
                with open(output_path, 'w+', encoding='utf-8') as f:
                    f.write(response.text)
                logger.info(f'Paper {arxiv_id} fetched successfully at: {output_path.relative_to(PROJECT_ROOT)}')
                return output_path
            else:
                logger.error(f'Server replied with status: {response.status_code}')
        except httpx.HTTPError as exc:
            logger.error(f"Network error: {exc}")
    return None

def strip_latex_comments(arxiv_id: str) -> Path | None:
    """Reads the raw file from papers directory, strips comments, and writes a cleaned version."""
    input_path = SAVE_DIR / 'raw' / f'{arxiv_id}.md'
    output_path = SAVE_DIR / 'cleaned' / f'{arxiv_id}_cleaned.md'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        logger.debug(f'Cleaned paper {arxiv_id} already exists at: {output_path.relative_to(PROJECT_ROOT)}')
        return output_path

    if not input_path.exists():
        logger.error(f"Error: Raw paper file not found at {input_path}")
        return None
        
    formula_text = input_path.read_text(encoding='utf-8')
    lines = formula_text.split('\n')
    cleaned = [l for l in lines if not re.match(r'^\s*%', l)]

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(cleaned))

    logger.info(f'Cleaned paper saved at: {output_path.relative_to(PROJECT_ROOT)}')
    return output_path

if __name__ == "__main__":
    attention_paper_id = '1706.03762'
    fetch_paper(attention_paper_id)
    strip_latex_comments(attention_paper_id)