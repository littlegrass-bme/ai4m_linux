import json,subprocess,hashlib
for a in json.load(open('files.json'))['_embedded']['stash:files']:
 if a['path'] in ('Li3PS4.xyz.zip','Li10GeP2S12.xyz.zip','README'):
    url='https://datadryad.org/downloads/file_stream/'+a['_links']['self']['href'].split('/')[-1]
    print(url,a['path'],a['size'],flush=True)
    subprocess.run(['curl','-sSL','--max-time','120',url,'-o',a['path']])
    print(hashlib.sha256(open(a['path'],'rb').read()).hexdigest()==a['digest'])
