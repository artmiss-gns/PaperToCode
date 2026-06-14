import httpx
import re

def fetch_paper(arxiv_id: str) -> None:
    url = f'https://markxiv.org/abs/{arxiv_id}'
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5'
    }
    
    with httpx.Client(http2=True, headers=headers) as client:
        try:
            response = client.get(url)
            if response.status_code == 200:
                with open(f'{arxiv_id}.md', 'w', encoding='utf-8') as f:
                    f.write(response.text)
                print(f'Paper {arxiv_id} fetched successfully.')
            else:
                print(f'Server replied with status: {response.status_code}')
        except httpx.HTTPError as exc:
            print(f"Network error: {exc}")

# cleaning the md file
def strip_latex_comments(arxiv_id: str) -> None:
    with open(f'{arxiv_id}.md', 'r', encoding='utf-8') as f:
        formula_text = f.read()
    lines = formula_text.split('\n')
    cleaned = [l for l in lines if not re.match(r'^\s*%', l)]
    with open(f'{arxiv_id}_cleaned.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(cleaned))



if __name__ == "__main__":
    attention_paper_id = '1706.03762'
    fetch_paper(attention_paper_id)
    strip_latex_comments(attention_paper_id)