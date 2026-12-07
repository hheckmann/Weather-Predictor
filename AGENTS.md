# Agent data-protection rules

- Treat API keys, tokens, passwords, private URLs, environment variables, and
  personal information as secrets. Never print, log, copy into source files,
  commit, or send them to another service or agent.
- Do not inspect or disclose secret values. If a secret is accidentally
  exposed, stop, tell the user without repeating it, and recommend revoking it.
- Keep local datasets, SQLite databases, and generated reports in the workspace.
  Do not upload or share their contents unless the user explicitly asks.
- Make external requests only to services needed for the user's task. Do not
  include private project data in those requests.
- Use environment variables or a local ignored `.env` file for credentials;
  never hard-code credentials. Keep placeholders in examples nonfunctional.
- Review staged files before committing and exclude secrets, local databases,
  and private datasets unless the user explicitly requests otherwise.

These instructions guide agents but are not a technical security boundary.
