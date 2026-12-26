"""Verify intact NPZ members inside partial gzip stored blocks using ZIP CRC32."""
from pathlib import Path
import mmap, re, zlib, struct, csv
root=Path(__file__).resolve().parent
targets={'696123','696128','696129','696138','720509','721236','2426427','985591','985582','950995','985592','985583'}
with (root/'verified.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow(['mp','volume','offset','verified'])
 for file in sorted(Path('/mnt/data/liflow').glob('*part.a?')):
  with file.open('rb') as stream,mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as data:
   for match in re.finditer(rb'mp_(\d+)\.npy',data):
    key=match[1].decode()
    if key not in targets:continue
    pos=match.start()-30
    if data[pos:pos+4]!=b'PK\x03\x04':continue
    crc,size,rawsize,n,e=struct.unpack_from('<IIIHH',data,pos+14)
    start=pos+30+n+e
    buf=bytearray()
    cursor=start
    while len(buf)<size and cursor<len(data):
     stop=data.find(b'\x00',cursor,min(len(data),cursor+size-len(buf)))
     if stop<0:
      buf.extend(data[cursor:cursor+size-len(buf)])
      break
     buf.extend(data[cursor:stop])
     if stop+5<len(data) and sum(struct.unpack_from('<HH',data,stop+1))==65535 and struct.unpack_from('<H',data,stop+1)[0]>10000:
      cursor=stop+5
     else:
      buf.append(0)
      cursor=stop+1
    try:raw=zlib.decompress(buf,-15)
    except zlib.error:raw=b''
    ok=len(raw)==rawsize and zlib.crc32(raw)==crc
    if ok:(root/f'{file.suffix[1:]}_mp_{key}.npy').write_bytes(raw)
    w.writerow(['mp-'+key,file.suffix[1:],pos,ok])
