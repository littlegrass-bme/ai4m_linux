import sys,tarfile,pathlib
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|',bufsize=1048576) as t:
 for m in t:
    print(m.name,m.size,flush=True)
    if m.name.endswith('.csv') and m.size<20000000:
        pathlib.Path('experiments/index_'+m.name.replace('/','_')).write_bytes(t.extractfile(m).read())
