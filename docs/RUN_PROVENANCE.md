# Protocol and provenance limitations

* Market-1501 results use official single-query 3,368 queries; gallery junk PID=-1 removed and PID=0 distractors retained. Same PID/same camera items are excluded at scoring time. No re-ranking.
* CUHK03-NP uses the official detected split: 767 training identities, 700 test identities, 1,400 queries. Not the custom CUHK03-FBV-S subset.
* The archived Market-1501 evaluation scores use three seeds 2026/4203/8841; individual checkpoint hashes and outputs must be verified by an independent rerun.
* The no-Transformer architecture is a proper ablation and slightly exceeds the full model on Market/CUHK03 in reported Rank-1/mAP. Do not hide this result.
* MOT20 zero-shot same-camera temporal retrieval is a custom protocol. It is neither an official multi-camera Re-ID benchmark nor a tracking evaluation.
* Supplemental source snapshots are incomplete where local/private paths would be required, and they are not claimed plug-and-play.
* Publication rights for third-party benchmark photographs are NOT granted by the code release.
