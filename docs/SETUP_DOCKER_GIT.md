# Setup guide: Docker + Git (for first-time users)

Windows commands are for **PowerShell**. Do the parts in order and stop at each ✅ check.

---

## Part 0: What Docker and Git are, in plain words

**Git** = a history of your code.
- Every time you "commit", Git saves a snapshot of all files with a message.
- You can go back to any snapshot, see who changed what, and work in a team without emailing zip files.
- **GitHub** = a website that stores a copy of your Git history online, so the team shares one repository ("repo").

**Docker** = a way to run your program inside a sealed box that already has everything it needs.

| Word | Meaning | Kitchen analogy |
| --- | --- | --- |
| **Dockerfile** | Text file with the steps to build the box: start from Linux + Python, install libraries, copy code | The recipe |
| **Image** | The built box, ready to start, stored on your laptop | The cake mix, packed |
| **Container** | One running copy of an image | The cake being baked |
| **docker-compose.yml** | Starts several containers together and connects them | The menu: which dishes, in which order |
| **Volume** | A folder on your laptop that the container can see | A shared shelf between kitchen and dining room |
| **Port** | A door from the container to your laptop, e.g. 8501 | The serving hatch |

**Why Docker for this project?**
- The same Python version and libraries for every team member and for Prof. Kern. No more "works on my laptop".
- Your laptop blocks `pip.exe`. Inside Docker, libraries install inside the container, so the block does not matter.
- The 3 online programs (OPC UA server, state client, dashboard) start with **one command**, and talk to each other like separate machines in a plant network.

**How our project is set up:**

```
Your laptop                               Docker
-----------                               -------------------------------------------------
data/raw.csv  ----(read-only volume)-->   pipeline      (runs once: data -> states)
outputs/      <---(volume)-------------   pipeline writes som_model.json, figures, KPIs
                                          opcua-server  (replays the CSV as OPC UA tags)  :4840
                                               ^   ^
                                               |   +------ dashboard (web page)        :8501
                                          state-client (state every simulated hour,
                                                        writes it back to the server)
Browser: http://localhost:8501  <------------  dashboard
```

---

## Part 1: Install the tools (once)

### 1.1 Check whether your laptop allows it

Your laptop blocked `pip.exe` with an "Application Control policy". That is either Windows **Smart App Control** or a policy set by an administrator. Docker Desktop needs **administrator rights** and **WSL 2** (a small Linux inside Windows).

1. Press Windows key → type `cmd` → right-click *Command Prompt* → *Run as administrator*.
   - If you are asked for an admin password you do not have, the laptop is managed: **go to Part 6 (no-install option)**.
2. In that admin window type `whoami /groups | find "S-1-5-32-544"`.
   - A line appears → you are an administrator → continue.

### 1.2 Install WSL 2

In the **admin** PowerShell (Windows key → type `powershell` → right-click → *Run as administrator*):

```
wsl --install
```

Restart the laptop when asked. After the restart a Ubuntu window may open and ask for a user name and password: choose any, remember them.

✅ Check: `wsl --status` shows "Default Version: 2".

### 1.3 Install Docker Desktop

1. Download from https://www.docker.com/products/docker-desktop/ (Windows, AMD64 for most laptops).
2. Run the installer. Keep **"Use WSL 2 instead of Hyper-V"** ticked.
3. Restart, then start **Docker Desktop** from the Start menu. Accept the terms. You can skip the sign-in.
4. Wait until the whale icon at the bottom left says **"Engine running"** (green).

✅ Check, in a normal PowerShell:

```
docker --version
docker run --rm hello-world
```

The second command prints "Hello from Docker!". That means Docker downloaded an image and ran a container. 🎉

### 1.4 Install Git

1. Download from https://git-scm.com/download/win and install with all default options.
2. Close and reopen PowerShell.
3. Tell Git who you are (once):

```
git config --global user.name "Mayank"
git config --global user.email "the-email-of-your-github-account"
git config --global init.defaultBranch main
```

✅ Check: `git --version` prints a version.

### 1.5 GitHub account

Create a free account at https://github.com if you do not have one. Use the same email as above.

---

## Part 2: Put the project in place

1. Unzip `kern_cs_docker.zip` to `C:\CaseStudy8\`, so you get `C:\CaseStudy8\kern_cs\`.
2. Copy the professor's CSV into `C:\CaseStudy8\kern_cs\data\` and name it `raw.csv`:

```
cd C:\CaseStudy8\kern_cs
Copy-Item "$env:USERPROFILE\Downloads\Gesamtdaten_Klaerwerk_2025_08_bis_2026_03.csv" "data\raw.csv"
```

✅ Check: `dir data` shows `raw.csv` (about 30 MB).

What is in the folder:

| File | What it is |
| --- | --- |
| `Dockerfile` | Recipe for our image (Python 3.12 + pandas, numpy, matplotlib, asyncua, streamlit) |
| `docker-compose.yml` | The 4 services: pipeline, opcua-server, state-client, dashboard |
| `requirements.txt` | The exact library versions |
| `.dockerignore` | Files Docker must not copy into the image (data, outputs) |
| `.gitignore` | Files Git must not save (data, outputs) |
| `src/` | All Python code |
| `data/` | The CSV. Stays on your laptop, never in Git |
| `outputs/` | Results. Created by the pipeline |

---

## Part 3: Run the project in Docker

Always from `C:\CaseStudy8\kern_cs`, with Docker Desktop running.

### 3.1 Build the image (first time: 3–5 min, later: seconds)

```
docker compose build
```

Docker reads the `Dockerfile`: downloads Python 3.12, installs the libraries, copies `src/`.

✅ Check: `docker images` lists `kern-cs`.

### 3.2 Run the offline pipeline (once, ~1 min)

```
docker compose run --rm pipeline
```

- `run` = start one container for one job.
- `--rm` = delete the container when finished. The results stay in `outputs/` on your laptop because of the volume.

✅ Check: it ends with "Pipeline finished", and `outputs\` has `som_model.json` and `fig1`–`fig10`.

### 3.3 Start the live system

```
docker compose up
```

You see the logs of all 3 services, each line prefixed with its name:
- `opcua-server-1 | server running at ...`
- `state-client-1 | connected ...`, then after about 72 s one line per simulated hour with the state
- `dashboard-1 | ... URL: http://0.0.0.0:8501`

Open **http://localhost:8501** in your browser: the live dashboard.

### 3.4 Stop

Press `Ctrl + C` in that window, then:

```
docker compose down
```

### 3.5 Useful extras

| Goal | Command |
| --- | --- |
| Run in the background (window stays free) | `docker compose up -d` |
| Show the logs of one service | `docker compose logs -f state-client` |
| See what is running | `docker compose ps` |
| After changing Python code | `docker compose up --build` |
| Change replay start or speed | edit `REPLAY_START` / `REPLAY_SPEED` in `docker-compose.yml`, then `docker compose up` |
| Look inside the OPC UA server | install UaExpert, connect to `opc.tcp://localhost:4840/kerncs/` |
| Free disk space | `docker system prune` |

### 3.6 Common problems

| Message | Fix |
| --- | --- |
| `error during connect ... docker_engine` | Docker Desktop is not started. Start it and wait for "Engine running" |
| `port is already allocated` | Something else uses 8501 or 4840. Close the other program, or change the left number in `ports:` e.g. `"8502:8501"` |
| `data/raw.csv not found` | Part 2, step 2 |
| Dashboard: "No trained model yet" | Run step 3.2 first |
| State client keeps "waiting for OPC UA server" | Check `docker compose logs opcua-server` for an error |
| WSL error during install | Enable "Virtualization" in the BIOS, or ask your IT |

---

## Part 4: Git + GitHub

### 4.1 First commit (on your laptop)

```
cd C:\CaseStudy8\kern_cs
git init
git status
```

`git status` lists the files Git will track. **Check that `data/raw.csv` is NOT in the list.** `.gitignore` excludes it on purpose: plant data can be confidential and is 30 MB. Ask Prof. Kern before sharing it anywhere.

```
git add .
git commit -m "Initial version: cleaning, KPIs, SOM states, OPC UA, dashboard, Docker"
```

✅ Check: `git log --oneline` shows one line.

### 4.2 Create the GitHub repo

1. On github.com: **+** (top right) → *New repository*.
2. Name: `kern-cs-wwtp-states`. Choose **Private**. Do **not** tick README, .gitignore or license (we already have them).
3. *Create repository*. GitHub shows a page with commands. Use these:

```
git remote add origin https://github.com/YOUR-USERNAME/kern-cs-wwtp-states.git
git push -u origin main
```

A browser window asks you to log in to GitHub: allow it.

✅ Check: refresh the GitHub page. Your files are there, and there is no `raw.csv`.

### 4.3 Add your teammates

GitHub repo → *Settings* → *Collaborators* → *Add people*.

They then run:

```
git clone https://github.com/YOUR-USERNAME/kern-cs-wwtp-states.git
cd kern-cs-wwtp-states
```

They copy the CSV into `data\raw.csv` themselves, then do Part 3.

### 4.4 Daily work cycle

```
git pull                         # 1. get the team's latest changes
# ... edit code, test with docker compose ...
git status                       # 2. what changed?
git add src/features.py          # 3. choose what to save
git commit -m "Add 6-hour window features"   # 4. snapshot with a clear message
git push                         # 5. share
```

Rules that save trouble:
- **Pull before you start, push when a piece works.** Small commits, often.
- One commit = one idea. Messages say *what* and *why*: "Fix novelty limit for continuous aeration", not "update".
- Never commit `data/` or passwords.
- Two people edit the same lines → Git reports a **conflict**. Open the file, keep the right lines, delete the `<<<<<<<`, `=======` and `>>>>>>>` markers, then `git add` and `git commit`. Ask me if it happens.

### 4.5 Optional, cleaner team work: branches

```
git switch -c feature/six-hour-windows    # own branch for a new idea
# ... work, commit ...
git push -u origin feature/six-hour-windows
```

On GitHub: *Compare & pull request* → a teammate reviews → *Merge*. The `main` branch then always works.

---

## Part 5: Without Docker, on your laptop (still works)

```
python -m pip install --user -r requirements.txt
python src/pipeline.py
python src/opcua_server.py          # terminal 1
python src/state_client.py          # terminal 2
streamlit run src/dashboard_web.py  # terminal 3 -> browser opens
```

If `streamlit` is blocked like `pip.exe`, use `python -m streamlit run src/dashboard_web.py`.

---

## Part 6: If you cannot install Docker (managed laptop)

Use **GitHub Codespaces**: a Linux computer in the browser that already has Docker. Personal GitHub accounts get a free monthly quota of hours; students can get more through the GitHub Student Developer Pack.

1. Push the repo to GitHub (Part 4). If the Git installer needs admin rights, use the **Portable** Git from the same download page, or upload the files on github.com: *Add file* → *Upload files*.
2. On the repo page: *Code* → *Codespaces* → *Create codespace on main*.
3. A VS Code window opens in the browser. In its terminal:
   - Upload `raw.csv` into `data/` (drag and drop into the file list).
   - Run `docker compose build`, `docker compose run --rm pipeline`, `docker compose up`.
4. Codespaces offers to open port 8501 in the browser: click *Open in Browser*.

Stop the codespace when done (*Codespaces* → *Stop*), so you do not use up your free hours. Check with Prof. Kern that the plant data may be uploaded to GitHub's servers, even privately.
