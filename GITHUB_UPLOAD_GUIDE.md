# GitHub upload guide

1. Review `LICENSE`, `CITATION.cff`, `README.md`, and
   `CODE_RELEASE_AUDIT.md`.
2. Create an empty public repository named `HISMAC`.
3. From `HISMAC_GitHub_Release/`, initialize and push:

```bash
git init
git add .
git commit -m "Initial HISMAC code release"
git branch -M main
git remote add origin https://github.com/OWNER/HISMAC.git
git push -u origin main
```

4. Replace `TO_BE_ADDED_AFTER_GITHUB_RELEASE` in `CITATION.cff` with the final
   repository URL.
5. Create a release tag:

```bash
git tag -a v1.0.0 -m "HISMAC v1.0.0"
git push origin v1.0.0
```

6. Confirm the repository is public and the README renders.
7. Add the repository URL to the manuscript's Code Availability section.

Suggested manuscript text:

```text
Code is available at https://github.com/OWNER/HISMAC.
```

Do not upload PAMAP2 data, checkpoints, credentials, server paths, or
third-party baseline source code.
