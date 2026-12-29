"""Fetch one public HTTPS image. Pin the validated address for each redirect."""
import socket, time, ipaddress, ssl
from urllib.parse import urlsplit,urljoin
import urllib3,certifi

MAX=15*1024*1024
def fetch_photo(url):
    deadline=time.monotonic()+20
    for _ in range(4):
        p=urlsplit(url.strip())
        if (p.scheme!='https' or not p.hostname or p.port not in (443,None)
            or p.username is not None or '%' in p.hostname or '\\' in p.netloc):
            raise ValueError
        host=p.hostname.encode('idna').decode('ascii')
        addresses=socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
        ips=[ipaddress.ip_address(a[4][0]) for a in addresses]
        if not ips or any(not a.is_global or a.is_multicast or a.is_reserved or
            (a.version==6 and (a.ipv4_mapped or a.sixtofour or a.teredo or a in ipaddress.ip_network('64:ff9b::/96'))) for a in ips):
            raise ValueError
        ip=min(ips,key=lambda a:a.version)
        with urllib3.HTTPSConnectionPool(str(ip),443,server_hostname=host,assert_hostname=host,
                cert_reqs=ssl.CERT_REQUIRED,ca_certs=certifi.where()) as pool:
            path=(p.path or '/')+('?'+p.query if p.query else '')
            r=pool.urlopen('GET',path,redirect=False,retries=False,preload_content=False,
                timeout=urllib3.Timeout(connect=5,read=6),headers={'Host':host,'Accept':'image/*','Accept-Encoding':'identity','User-Agent':'PhotoCheck/1.0'})
            try:
                if r.status in (301,302,303,307,308):
                    url=urljoin(url,r.headers['Location'])
                    continue
                if r.status!=200 or int(r.headers.get('Content-Length','0'))>MAX or r.headers.get('Content-Encoding','identity')!='identity':
                    raise ValueError
                data=bytearray()
                for chunk in r.stream(65536,decode_content=False):
                    data.extend(chunk)
                    if len(data)>MAX or time.monotonic()>deadline: raise ValueError
                return bytes(data)
            finally:
                r.close()
    raise ValueError
