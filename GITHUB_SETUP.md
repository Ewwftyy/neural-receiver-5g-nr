# Publishing this project to GitHub (Windows, step by step)

## 1. Install Git (once)

Download from https://git-scm.com/download/win and install with the default options. The
installer includes Git Credential Manager, which handles GitHub sign-in through your browser,
so you never type a password into the terminal.

Close and reopen PowerShell, then check:

```powershell
git --version
```

## 2. Tell Git who you are (once)

```powershell
git config --global user.name "Efty Al Rabby"
git config --global user.email "your-github-email@example.com"
```

Use the same email as your GitHub account.

## 3. Create the repository on GitHub

1. Go to https://github.com/new while signed in.
2. Repository name: `neural-receiver-5g-nr`
3. Choose Public or Private (Private is fine for now; make it public when the paper is out).
4. Do NOT tick "Add a README", ".gitignore", or "license" - this project already has them.
5. Click "Create repository" and leave the page open; you need the URL it shows.

## 4. Prepare the local folder

```powershell
cd D:\Research\NRX\nrx_project
```

Check what Git would include before committing anything:

```powershell
git init
git add -A
git status --short
```

Review the list. If you see anything unexpected (large data files, virtual environments), tell
Claude before continuing; `.gitignore` already excludes the usual suspects.

Check the total size that will be uploaded:

```powershell
(Get-ChildItem -Recurse -File | Where-Object {$_.FullName -notlike "*\.git\*"} | Measure-Object -Property Length -Sum).Sum / 1MB
```

Under ~100 MB is comfortable. GitHub rejects individual files above 100 MB.

## 5. First commit and push

```powershell
git commit -m "Neural and hybrid receivers for 5G NR PUSCH: code, configs, results"
git branch -M main
git remote add origin https://github.com/USERNAME/neural-receiver-5g-nr.git
git push -u origin main
```

Replace `USERNAME` with your GitHub username. A browser window opens for sign-in the first time.

## 6. Saving later changes

Whenever you change something:

```powershell
git add -A
git commit -m "Short description of what changed"
git push
```

## 7. Before the paper goes out

- Edit `CITATION.cff` and replace `USERNAME` with your GitHub username.
- Make the repository public.
- Create a release (Releases -> "Create a new release", tag `v1.0`) so the paper can cite a fixed
  version rather than a moving branch.
- Optional: connect the repository to Zenodo (https://zenodo.org/account/settings/github/) before
  making the release. Zenodo then mints a DOI for the code, which is the standard way to cite
  software in an IEEE paper.

## If something goes wrong

- **"fatal: not a git repository"**: you are in the wrong folder; `cd D:\Research\NRX\nrx_project`.
- **Push rejected for large files**: remove the file, add it to `.gitignore`, then
  `git rm --cached path\to\file` and commit again.
- **Wrong files committed**: `git reset` (before committing) or ask before rewriting history.
