# Agent Guidelines

- After each behavioral change is verified to pass all relevant checks/tests, create a focused git commit for that change (do not push unless explicitly requested).
- After each behavioral change, check whether the documentation (e.g., `README.md`, `README_zh.md`, guides) needs to be updated and update it promptly.
- Never hardcode local/absolute filesystem paths in code, comments, UI placeholders, tests, or documentation; use generic placeholders like `/path/to/...` (or relative paths).
- Keep all code, tests, comments, UI placeholders, docs, and commit messages sanitized: never include real API keys/tokens, personal emails/usernames, non-loopback private IPs, or real local/personal/NSFW dataset, folder, or trigger-word names (use neutral placeholders such as `demo_dataset`, `my_lora`, `ohwx_char`, or `EMPTY`). Never commit local configs, datasets, reports, or generated galleries.
- When working on LoRA training (dataset curation, captioning, training config, or checkpoint evaluation), if `docs/lora_training_playbook.md` exists locally, read it first.
