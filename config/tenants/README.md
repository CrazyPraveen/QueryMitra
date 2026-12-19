# Per-tenant understanding overrides

Create `<tenant_id>.understanding.toml` in this folder to override
`../understanding.toml` for one business only. It is deep-merged over
the base file: tables merge key-by-key, lists replace, and
`[vocabulary.extra]` lists append synonyms.

Example `acme.understanding.toml`:

```toml
[thresholds]
sample_limit = 3

[vocabulary.extra]
sum = ["turnover", "billing"]
```

No code change or redeploy of other tenants is needed; the tenant's
next question uses the merged rules.
