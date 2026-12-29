"""File-only controls. Never use path, identifier or embedded text as predictors."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, JpegImagePlugin
from ledger import save, table, digest
from review_controls import cohort, OUT, REPORT, main
from controls import save as arrays
from threadpoolctl import threadpool_limits


def extract():
    ids, y, _, _, _, audit = cohort()
    REPORT.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    archive = hashlib.sha256()
    features, hues = [], []
    fields = ["bytes","width","height","subsampling","progressive","exif_present","icc_present",
              "jfif_unit","density_x","density_y","quant_luma_mean","quant_chroma_mean","bytes_per_pixel"]
    quant_tables = set()
    for i, ident in enumerate(ids):
        src = Path("private/Tongue_Images")/ident
        archive.update(f"{ident} {digest(src)}\n".encode())
        with Image.open(src) as img:
            assert img.format == "JPEG"
            q = img.quantization
            quant_tables.add(json.dumps(q,sort_keys=True))
            info = img.info
            size = src.stat().st_size
            features.append([size,*img.size,JpegImagePlugin.get_sampling(img),int(bool(info.get("progressive"))),
                int("exif" in info), int("icc_profile" in info),info.get("jfif_unit",-1),
                *info.get("jfif_density",(-1,-1)),np.mean(q.get(0,[-1])),np.mean(q.get(1,[-1])),
                size/(img.width*img.height)])
            rgb = np.asarray(img.convert("RGB").resize((224,224),Image.Resampling.BILINEAR))
        hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        good = (rgb.max(2)>10) & (hsv[:,:,1]>0)
        angle = hsv[:,:,0][good].astype(float)*np.pi/90
        hues.append(np.degrees(np.arctan2(np.sin(angle).mean(),np.cos(angle).mean())))
        if (i+1)%500==0: print(i+1,flush=True)
    assert archive.hexdigest()==audit["image_inventory_sha256"]
    x = np.asarray(features,float)
    hue = np.asarray(hues)
    assert np.isfinite(x).all() and np.isfinite(hue).all() and x.shape==(5717,len(fields))
    arrays(OUT/"metadata.npz",ids=ids,x=x,hue=hue)
    save(REPORT/"file-profile.json",dict(distinct={k:int(len(np.unique(v))) for k,v in zip(fields,x.T)},
        quantisation_table_sets=len(quant_tables),hue="Circular degrees on 224px foreground, max RGB >10 and saturation >0."))
    records=[]
    for j,idx in enumerate(np.array_split(np.arange(len(y)),20)):
        h=np.radians(hue[idx])
        records.append(dict(bin=j+1, n=len(idx),positive=int(y[idx].sum()),prevalence=y[idx].mean(),
                        hue_deg=np.degrees(np.arctan2(np.sin(h).mean(),np.cos(h).mean()))))
    table(REPORT/"order-bins.csv",records)


if __name__=="__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=2):
        extract()
        main("metadata")
