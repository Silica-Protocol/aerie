# Silica native FAP25 integration

Base: upstream a16z/aerie@49b6c212c209286c536196f53618823ffdf0e899. Research: Silica-Protocol/pq-research@ddc0ce0962c2d7b40366820aa9a8366d9d81435b, FAP25 run 47589835251, artifact 15963314463 (SHA256 defa7c4e00a8f68a1290b88e90135350e2f7a6c6c5a8e8543fcf50cfa6f280d4).

Port FAP06f compact integer lift with Cauchy-Schwarz bound and wide fallback, FAP16 bounded joined worker ingress, FAP01b native target row contraction, FAP07g bounded mixed owner grouping and coefficient-only folds, FAP17 exact zero suffix work elimination, and FAP18 removal of dummy compression warmup. Exact research reconstruction blob IDs (before removal of diagnostic logs and dead warmup helper):

- `crates/aerie-falcon-witness/src/direct/compact.rs`: `8b957eda997e4a3e44e98a8212a71e7a0134845a`
- `crates/aerie-falcon/src/protocol/ring/targets.rs`: `f23b2783393038f784f31815ed0a6392de88e8fb`
- `crates/aerie-falcon/src/protocol/ring.rs`: `a3d3b5bf7478501a4e716f18bb38c2b1b7b98e88`
- `crates/aerie-prover/src/protocol/projection/forward.rs`: `ad7b2158ec2aed4261961397c80a3514366f3aa3`
- `crates/aerie-prover/src/protocol/source_tables.rs`: `f8864200af3e6b744a3468b5fa92d6a7787d2e81`
- `crates/aerie-prover/src/protocol/ring.rs`: `dda508ff2a129f4fd8c9d49313a1aa304b879571`
- `crates/aerie-prover/src/protocol/ring/exact_convolution.rs`: `7c0b627471dd54594c4068eb1ab136bcd8ffecd5`
- `crates/aerie-prover/src/protocol/stage3/ring_functional.rs`: `589edf8dd8013ecdc3564cf399c5126b788d1b40`
- `crates/aerie-prover/src/protocol/stage3/fused_rounds.rs`: `5322972cf43414d670535c0ce12fb7000ef1a093`
- `crates/aerie-prover/src/protocol/pcs/setup.rs`: `17d2e9136f6238a5f7a8748f7a9bf4ece5b949ae`

No changes to parameters, real commitment schedules, proof format, transcript, authority, Akita/Jolt pins or catalog. Research-only diagnostics excluded. Core keeps its 1024 limit. Parallel ingress is opt-in at the caller; real node concurrency is separately gated. This dependency PR is not production or protocol activation.
