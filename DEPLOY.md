# Deploy Smoke Trail for free

The public app reads only the eight files in `data/public/`. It needs no API keys. The separate GitHub Actions job refreshes the live bundle every three hours. GitHub can delay scheduled jobs, so the app shows the snapshot time in IST. Any refresh failure appears in the app, and values from that source are kept from the last successful export. Forecasts stay on the most recent successful run if any forecast input fails.

## Create the GitHub repository

1. Sign in to [GitHub](https://github.com/) and open [New repository](https://github.com/new).
2. Choose your account under **Owner**. Enter `smoke-trail` as the repository name and choose **Public**.
3. Leave **Add a README**, **.gitignore**, and **license** unset. Click **Create repository**.
4. In PowerShell, replace `YOUR-USERNAME` with your GitHub username, then run:

```powershell
Set-Location "$env:USERPROFILE\Projects\smoke-trail"
git status --short --branch
git remote add origin https://github.com/YOUR-USERNAME/smoke-trail.git
git push -u origin main
```

If `origin` already exists, inspect it with `git remote -v` and use `git remote set-url origin https://github.com/YOUR-USERNAME/smoke-trail.git` before the push. Authenticate as Git requests. You can also replace the GitHub URL placeholder near the bottom of `app/streamlit_app.py`, commit that change, and push it.

## Add two GitHub Actions secrets

1. Open the new repository's **Settings** tab.
2. Select **Secrets and variables** → **Actions** → **New repository secret**.
3. Name it `FIRMS_MAP_KEY`. Paste your NASA FIRMS key into **Secret** and click **Add secret**.
4. Create `OPENAQ_API_KEY` the same way using your OpenAQ key.
5. Keep both values out of Git and out of the Streamlit deployment settings.

## Run the first refresh

1. Go to the repository's **Actions** tab. If offered an enable prompt, enable Actions for this repository.
2. Click **Refresh public data** on the left. Click **Run workflow**, select **main**, and click the green **Run workflow** button.
3. Open the run and wait for **Collect fresh inputs and predict**, **Export public data**, and **Commit changed public files** to finish.
4. Open `data/public/status.json` on `main`. Verify that its snapshot time advanced and `failures` is empty. A no-change run makes no commit.
5. Before future local changes, use `git pull --ff-only` to incorporate refresh commits.

The workflow explicitly grants its built-in token permission to update `main`. If you later protect `main` or require pull requests, review the repository rules so this scheduled data update can still write.

## Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) and connect GitHub when prompted.
2. Click **Create app** → **Yup, I have an app**.
3. Enter `YOUR-USERNAME/smoke-trail` as **Repository**, `main` as **Branch**, and `app/streamlit_app.py` as **Main file path**.
4. In **App URL**, enter an available custom subdomain such as `smoke-trail-delhi`. The public URL will be `https://smoke-trail-delhi.streamlit.app/` if you can claim that name.
5. Click **Advanced settings**, select **Python 3.11**, leave **Secrets** empty, and click **Save**.
6. Click **Deploy**. Open the public URL and check the home page, the IST snapshot time, and an October or November Replay event.

To change the subdomain later, open the app's menu in the Community Cloud workspace, choose **Settings** → **General**, and change **Custom subdomain**.

## Local commands

```powershell
if (!(Test-Path .venv)) { py -3.11 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

If you are starting on a new Windows machine, install Python 3.11 with the Python launcher first. This project already has a local virtual environment.

For maintenance, install `requirements-dev.txt`, then use the following commands from the repository root. The local collector accepts environment variables, `.streamlit/secrets.toml`, or `.env`.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m smoketrail.live
.\.venv\Scripts\python.exe -m smoketrail.export_public_bundle
```

With the full local training data, add `--rebuild-replay` to regenerate the archived predictions. A routine refresh retains the committed replay file. If you retrain, stage the new manifest and the four model files it names, along with any updated evaluation CSVs.

[GitHub Actions secrets documentation](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-secrets) · [Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
