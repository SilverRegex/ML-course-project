"""One small publisher-page request per edition. Document or stop; never request data files."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / 'runtime/contact_tracking_source'
SLUGS = ('nfl-player-contact-detection', 'nfl-health-and-safety-helmet-assignment')


def fetch(slug):
    import kaggle
    dest = HERE / (slug + '.json')
    if dest.exists():
        raise FileExistsError('Review the existing receipt before making another request')
    result = dict(edition=slug, utc=datetime.now(timezone.utc).isoformat(), sdk=version('kaggle'),
                  operation='competition_list_pages', files_requested=0,
                  rules_url=f'https://www.kaggle.com/competitions/{slug}/rules')
    try:
        pages = kaggle.api.competition_list_pages(slug)
    except Exception as error:
        response = getattr(error, 'response', None)
        result.update(state='stopped', exception_type=type(error).__name__,
                      http_status=getattr(response, 'status_code', None))
    else:
        result.update(state='metadata_received', pages={})
        for page in pages:
            content = page.content.encode('utf-8')
            result['pages'][page.name] = {'utf8_bytes':len(content), 'sha256':sha256(content).hexdigest()}
            if page.name in ('rules','data-description','description','timeline'):
                (RUNTIME / f'{slug}.{page.name}.txt').write_bytes(content)
    dest.write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    logging.disable(logging.CRITICAL)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    # Import once before parallel access to the SDK's initialized client.
    import kaggle
    with ThreadPoolExecutor(max_workers=2) as pool:
        for record in pool.map(fetch, SLUGS):
            print(json.dumps(record), flush=True)
