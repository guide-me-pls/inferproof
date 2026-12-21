## What changed

Describe the inference behavior, contract, or evidence this pull request changes.

## Evidence

- [ ] Exact token-id comparison included or updated.
- [ ] Quality suite included when approximate output is intentional.
- [ ] Raw result JSON committed for performance claims.
- [ ] Repeated runs aggregated when the difference is close to noise.
- [ ] Environment and reproduction command recorded.
- [ ] Reversal condition documented.

## Checks

- [ ] `PYTHONPATH=src python3 -m unittest discover -s tests -v`
- [ ] `ruff check .`
- [ ] `uv build`

## Remaining uncertainty

State what was not verified, especially unavailable GPU backends or live servers.
