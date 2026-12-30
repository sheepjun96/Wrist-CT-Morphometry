# Publishing

Suggested repository name:

```text
wrist-ct-morphometry
```

Suggested description:

```text
A 3D Slicer framework for CT-based wrist bone morphometry with interactive landmark review, axis estimation, and reproducible measurement export.
```

Create an empty GitHub repository with this name. Leave the README, license, and gitignore initialization options unchecked because the local release already contains its README and gitignore.

Run the following in PowerShell from the code-only release folder. Replace the local folder, `YOUR_ACCOUNT`, and `YOUR_NOREPLY_EMAIL` before running. Use the GitHub-provided noreply address from your account's email settings to keep a personal email out of commit metadata. [GitHub email documentation](https://docs.github.com/en/account-and-profile/concepts/email-addresses)

```powershell
Set-Location 'C:\path\to\wrist-ct-morphometry'
git init -b main
git config user.name "YOUR_ACCOUNT"
git config user.email "YOUR_NOREPLY_EMAIL"
git add .
git status --short
git diff --cached --stat
git commit -m "Initial framework release"
git remote add origin https://github.com/YOUR_ACCOUNT/wrist-ct-morphometry.git
git push -u origin main
```

GitHub authentication must already be configured in Git or Git Credential Manager. Do not place an access token in these commands or source files.

The `.gitignore` permits only the listed source files, documentation, and placeholder example. Do not use `git add -f` to include local datasets, manifests, results, or backups. If adding source files later, extend the allowlist explicitly.
