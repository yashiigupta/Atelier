# Query images for the benchmark

Local reference photos that `query_image_url` entries can point at (relative
paths resolve against `benchmark/`; remote URLs also work).

`q11.jpg` … `q25.jpg` are the **real-world photo queries** used by the extended
hard split (`benchmark/extended/test_queries_realworld.json`): Pinterest
screenshots and phone photos with backgrounds, mirror angles and clutter —
cropped of any UI chrome. The primary 10-query set references marketplace /
stock images by URL and needs nothing from this directory.

The distinction matters when reading results: catalog-style images are the
easy distribution, real-world photos are the hard one, and the two are always
reported separately (see `benchmark/extended/README.md`).
