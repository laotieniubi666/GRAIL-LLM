# Public-release checklist

Before publishing a fork or experiment bundle:

- [ ] Replace placeholder repository metadata in `pyproject.toml` if adding a host.
- [ ] Record exact UD commits in `data/raw/ud/manifest.json`.
- [ ] Record model and tokenizer commit hashes, dtype, hardware, and package lock.
- [ ] Archive every prompt variant and decoding parameter.
- [ ] Store raw model JSON separately from parsed evidence.
- [ ] Add a data card for expert labels and report annotator agreement.
- [ ] Do not commit licensed YACLC training records.
- [ ] Distinguish synthetic, transcribed, derived, and observed data in filenames.
- [ ] Run `python scripts/validate_install.py` in a clean environment.
- [ ] Add a release tag and checksum for the ZIP or source archive.
