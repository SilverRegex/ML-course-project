"""Count pass-event candidates across the CC BY 4.0 release, independently of track recovery."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import xml.etree.ElementTree as ET
import requests
from sample import HERE,RUN


def inventory():
    meta=json.loads((RUN/'figv1.metadata').read_bytes())
    assert meta['license']['url']=='https://creativecommons.org/licenses/by/4.0/'
    def one(f):
        p=RUN/f['name']
        if not p.exists():
            res=requests.get(f['download_url'],timeout=30);res.raise_for_status();p.write_bytes(res.content)
        if hashlib.md5(p.read_bytes()).hexdigest()!=f['computed_md5']:raise ValueError('Event XML checksum mismatch')
        plays=[e.find('.//Play') for e in ET.parse(p).iter('Event') if e.find('.//Play/Pass') is not None]
        named=[a for a in plays if a.get('Evaluation')=='successfullyCompleted' and a.get('Recipient')]
        return dict(match=f['name'].split('-')[-1][:-4],xml_bytes=f['size'],file_id=f['id'],md5=f['computed_md5'],
                    pass_elements=len(plays),completed_high_named=sum(x.get('Height')=='high' for x in named),completed_named=len(named))
    with ThreadPoolExecutor(7) as pool: reports=list(pool.map(one,[f for f in meta['files'] if 'events_raw' in f['name']]))
    result=dict(scope='Official event XML inventories only. Trajectory and contact verification confined to the separate two-minute sample.',
                dataset_files=len(meta['files']),dataset_bytes=sum(f['size'] for f in meta['files']),events=reports)
    result.update({k:sum(row[k] for row in reports) for k in ('pass_elements','completed_high_named','completed_named')})
    (HERE/'event_inventory.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':inventory()
