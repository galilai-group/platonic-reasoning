# flickr-train: pairs that only FIT a map

The 29,000 Flickr30k training pairs (`prh.data.flickr_pairs(('train',))`), used only to fit the linear map from an anchor's image features to a text JEPA's space (`platonic/domain.py caption ... fit:flickr-train:<k>`). No network is trained on them.

Build (prh-proof downloads Flickr30k):

```bash
python -c "import platonic; from prh import data; d = data.flickr_pairs(('train',)); d.assign(path=d.path.astype(str))[['path', 'captions']].to_parquet('data/domains/flickr-train/val.parquet', index=False)"
```
