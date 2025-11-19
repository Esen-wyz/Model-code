import requests, zipfile, io

url = "https://github.com/yunlongdong/FCN-pytorch/archive/refs/heads/master.zip"
r = requests.get(url)
z = zipfile.ZipFile(io.BytesIO(r.content))
z.extractall("FCN-pytorch")  # 解压到当前目录
print("仓库下载完成 ✅")
