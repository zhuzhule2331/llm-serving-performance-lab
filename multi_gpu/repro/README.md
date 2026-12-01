# Source-to-evidence map

`source_evidence.csv` records original path/hash, public path/hash, class, and sanitization
changes. The map is intentionally conservative:

- `ORIGINAL_VERIFIED` — copied R7 source with only a provenance header/whitespace note
  where applicable;
- `ORIGINAL_SANITIZED` — selected source with a path or provenance header change;
- `ORIGINAL_CONTRACT_SANITIZED` — original contract JSON with server paths redacted;
- `PORTED` — path-free public overlay or cleaned CPU code;
- `OMITTED_UPSTREAM_FULL_FILE` — full upstream patched file not copied; only the minimal
  patch is public;
- `AGGREGATE_A` — copied R6/R7 aggregate data or runtime facts verified against the
  corresponding archive;
- `HISTORICAL_RECORD_H` — transcribed source/result whose run identity is absent;
- `SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED` — recovered MG02 source with no original
  run `source_sha256.txt`;
- `RECOVERED_SOURCE_FRAGMENT_RUNTIME_UNVERIFIED` — verbatim MG02 fragments, not a
  compilable kernel;
- `SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED` — recovered MG03 source whose launcher
  payload matches, but no GPU log/result is present.

The source map is a reading aid, not a claim that every original artifact is present.
R6 aggregate and runtime evidence is A-grade; R5 and the MG02/MG03 run identities are not.
