# Historical evidence — distinct experiments

These are measurements of the historical research prototype, **not of this safer wrapper**. The private database/query copies, public validation, runtime checks, locking and explicit build target were added afterward. No new performance experiment accompanied this release candidate.

## Original frozen held-out experiment

The original experiment used one CPU thread on an AMD EPYC 9V74, identical normalized stored float32 arrays, current pinned Faiss/USearch comparators and 32 heldout queries per dataset. Development and heldout queries were separated before tuning. One candidate was frozen before the heldout run.

| Dataset | Workload | Candidate | Fastest valid measured comparator | Comparator time | Ratio |
|---|---|---:|---|---:|---:|
| GloVe-100 | Single k=10 | 9.696 ms/query | Faiss Flat | 17.869 ms/query | 1.843x |
| NYTimes-256 | Single k=10 | 4.157 ms/query | Unrotated Panorama 8 | 13.406 ms/query | 3.225x |
| GloVe-100 | Batch32 k=100 | 224.313 ms/batch | Faiss Flat BLAS | 202.607 ms/batch | 0.903x |
| NYTimes-256 | Batch32 k=100 | 89.495 ms/batch | Faiss Flat BLAS | 122.409 ms/batch | 1.368x |

The GloVe online gain is below the approximate 2x compelling screen; its batch result is a loss. The NYTimes batch gain is smaller than the online gain. No pooled score hides these results. All 20 method/workload top-k membership records were valid; boundary-tie substitutions from USearch were accepted. Index construction, preprocessing, original-plus-compressed storage, all repetitions and failed development steps remain in the original report.

The historical logical index stored 653,299,728 bytes for GloVe and 378,160,000 for NYTimes, respectively 38.00% and 27.34% above raw Flat storage. These include original coordinates once. The safer wrapper's coexistence with caller storage adds the separate copy costs in README.md.

## Separate PCA/Panorama challenge

After the original result, a separately frozen comparison addressed a concrete stronger-comparator risk. Full-dimensional orthogonal Faiss PCA used no whitening/reduction, and exact Panorama levels 4 and 8 used the fixed transform. All 32 **already-consumed** queries were disclosed integration fixtures, not a second blind sample. Three paired repetitions randomized method order per query and included query-transform costs.

| Dataset | Unchanged historical candidate | PCA/Panorama 4 | PCA/Panorama 8 | Ratio vs faster PCA baseline |
|---|---:|---:|---:|---:|
| GloVe-100 | 10.187 ms/query | 27.273 ms/query | 31.742 ms/query | 2.677x |
| NYTimes-256 | 4.710 ms/query | 10.687 ms/query | 11.214 ms/query | 2.269x |

All 18 dataset/method/repetition correctness checks passed on the original canonical metric. Full float32 PCA transforms can introduce rounding despite mathematical orthogonality; observed membership agreement is not a universal proof of canonical equivalence. PCA strengthened the measured NYTimes baseline, and the same-run online signal survived. This challenge did not rerun Flat, alter the original batch results or establish dominance over every possible transform pipeline.

The practical signal is therefore **online-search-specific and hardware/data-specific**. A consistent substantial reference-neighbor-generation batch advantage was not established. External adoption and production readiness were not established. Original fixed method order, one initial warmup, sample size, warm data, and cumulative shared-process RSS limits remain explicit in the reports. The separate paired challenge must not be pooled into a new blind claim.

## Immutable complete record

`evidence/historical_experiment.zip` contains both complete reports, all original archive entries unchanged, both frozen protocols, source/binary pins, every result/repetition, provenance, resource receipts and caveats. Its historical binaries are segregated evidence, not runtime installation inputs. It contains no raw or normalized datasets or downloaded wheels.

SHA256: `6103c3ac476ef527d4fea68d087b5e4d3adce165ae4f30454cf1b054d8eb635e`  
Size: 439,370 bytes. Original protocol SHA256: `59eb143d1bbf198334d5f6ae2c522934e0c09f2a16cb98355ba605fd9added12`. PCA challenge protocol SHA256: `9fe9eb0bf30d1d80726a110f5f737bfc5679faa49350f952e25063b56b451e33`.

The evidence archive intentionally retains its original historical metadata, including original execution paths/deadlines. Those scripts are not installation commands for this runtime.

## Source URLs, hashes and terms

| Source | URL | Pinned identity |
|---|---|---|
| GloVe-100 HDF5 | https://ann-benchmarks.com/glove-100-angular.hdf5 | SHA256 `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |
| NYTimes-256 HDF5 | https://ann-benchmarks.com/nytimes-256-angular.hdf5 | SHA256 `6ad5d2cde6d6a6f21528d541901304ebfd40885d6ce6afae37bccbe278254a93` |
| Faiss | https://github.com/facebookresearch/faiss | 1.16.0; exact wheel URL/SHA in historical dependencies/download ledgers |
| USearch | https://github.com/unum-cloud/usearch | 2.26.6; NumKong 7.8.7; exact wheel URLs/SHAs in historical ledgers |
| GloVe provenance/terms | https://nlp.stanford.edu/projects/glove/ | Historical source record identifies pretrained vectors under ODC PDDL 1.0 |
| NYTimes derivative provenance/terms | https://archive.ics.uci.edu/dataset/164/bag%2Bof%2Bwords | UCI Bag of Words, David Newman (2008), DOI 10.24432/C5ZG6P; historical source record displays CC BY 4.0 |

The pinned Faiss wheel was published 2026-11-10, USearch 2026-10-25 and NumKong 2026-11-01. The historical ledgers preserve retrieved source URLs, dates, hashes and terms. They are evidence dependencies only. The new authored runtime needs NumPy and a compiler; no third-party search-library code or data is included or relicensed.
