# list/download a public OneDrive share anonymously, the way the web page does
import json,sys,base64,urllib.request as u
UA={"User-Agent":"Mozilla/5.0"}
def req(url,data=None,h={}):
    return json.load(u.urlopen(u.Request(url,data=data,headers={**UA,**h}),timeout=60))
tok=req("https://api-badgerp.svc.ms/v1.0/token",json.dumps({"appId":"5cbed6ac-a083-4e14-b191-b4ba07653de2"}).encode(),{"Content-Type":"application/json"})["token"]
H={"Authorization":"Badger "+tok,"Prefer":"autoredeem"}
def ls(item,pre=""):
    r=req(item+"/children?$top=200",None,H)
    for c in r["value"]:
        print(pre+c["name"],c.get("size"),"dir" if "folder" in c else ""); 
        yield pre+c["name"],c
        if "folder" in c:
            d=c["parentReference"]["driveId"]; yield from ls(f"https://my.microsoftpersonalcontent.com/_api/v2.0/drives/{d}/items/{c['id']}",pre+c["name"]+"/")
link=sys.argv[1]; s="u!"+base64.urlsafe_b64encode(link.encode()).decode().rstrip("=")
want=sys.argv[2:]
for n,c in ls(f"https://my.microsoftpersonalcontent.com/_api/v2.0/shares/{s}/driveitem"):
    if any(w in n for w in want) and "@content.downloadUrl" in c:
        u.urlretrieve(c["@content.downloadUrl"],"dl/"+n.replace("/","_")); print("  saved",n)
