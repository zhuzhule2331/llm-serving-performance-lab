# Source-to-evidence map

`source_evidence.csv` records original path/hash, public path/hash, class, and sanitization
changes. The map is intentionally conservative:

- `ORIGINAL_VERIFIED` — copied R7 source with only a provenance header where noted;
- `ORIGINAL_CONTRACT_SANITIZED` — original contract JSON with server paths redacted;
- `PORTED` — path-free public overlay code;
- `OMITTED_UPSTREAM_FULL_FILE` — full upstream patched file not copied; only the minimal patch
  is public;
- `AGGREGATE_A` — copied R7 aggregate CSV;
- `HISTORICAL_RECORD_H` — transcribed R5/R6/MG02 record data; raw source/archive absent.

The source map is a reading aid, not a claim that every original artifact is present.
