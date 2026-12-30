# urban-waste-optimisation
A spatial optimisation system for recommending urban waste collection point locations using street-network walking distances and optimisation algorithms


Full guide: [docs/System_Documentation.pdf](docs/System_Documentation.pdf)

**The collection points and candidate sites are still placeholders, so the results here are not findings.**

## Step 1: the optimisation engine

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m pytest
    .venv\Scripts\python demo.py --p 8 --threshold 300

`demo.py` uses a made-up town. Its numbers test the code; they are not findings.

- `wasteopt/instance.py`: problem data and the made-up town
- `wasteopt/algorithms.py`: K-means, greedy, local search, exact p-median and coverage
- `wasteopt/metrics.py`: average and maximum distance, coverage, underserved, optimality gaps

The exact p-median uses our own branch and bound with Lagrangian lower bounds,
because the textbook integer program stalled at 1,000 points x 100 sites. It is
checked against brute force, CBC and HiGHS. If it reaches the time limit it
returns its best answer plus a bound, so the remaining gap can be reported.
Exact coverage uses PuLP with the CBC solver.

## Step 2: Embu data

    .venv\Scripts\python prepare_embu.py
    .venv\Scripts\python demo.py --data data/processed/embu.npz --p 12 --threshold 500

Streets come from OpenStreetMap. Population comes from WorldPop 2020
(constrained, 100 m); `prepare_embu.py` prints the download link if the file is
missing. Results go to `data/processed/`.

Until you add your survey, the existing points and candidate sites are
PLACEHOLDERS and any results are meaningless. Add these files, each with the
columns `point_id,lat,lon` and, if you like, `name` (the place name shown on the
map), and run the script again:

- `data/survey/existing_points.csv`
- `data/survey/candidate_sites.csv`

`data/processed/distance_check.csv` lists 30 random routes for checking the
distances (NFR1): open each link and fill in `measured_m`.

The second population estimate shares the same total out by building footprint
area. It assumes bigger buildings hold more people, which is wrong for shops and
schools, so use it only as a check. It needs Microsoft's building file for this
area (quadkey 300110101, linked from
https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv)
saved as `data/raw/ms_buildings_300110101.csv.gz`.

Data credits: (c) OpenStreetMap contributors (ODbL); WorldPop (CC BY 4.0);
Microsoft Global ML Building Footprints (ODbL).

## Web tool

Build the page once, and again after changing anything in `web/src` (needs Node.js):

    cd web
    npm install
    npm run build
    cd ..

Start it, then open http://127.0.0.1:8000 (Ctrl+C stops it):

    .venv\Scripts\python serve.py

Restart it after running `prepare_embu.py`, so it loads the new data. The API is
documented at http://127.0.0.1:8000/docs. The map drawn from saved data works
without internet; the button at its lower left switches to online OpenStreetMap.

### Administrator

Create an account, or change its password, with:

    .venv\Scripts\python manage.py set-admin NAME

Then use **Admin** at the top right of the page to upload survey files or delete
runs. Everything else needs no login. The tool accepts connections from this
computer only. Before putting it online, run it behind a web server with HTTPS.

### Database

`serve.py` starts a private PostgreSQL 17 with PostGIS 3.7 from `.postgres`, on
port 5433, and stops it on exit. Its files are in `data/pgdata` and its password
is in `data/secrets.json`; keep both private and together. The tables are defined
in `server/schema.sql`. Distances stay in `data/processed` as array files.

On a new computer, make `.postgres` from the `bin`, `lib` and `share` folders of
these two downloads (keep the PostgreSQL copy of any file found in both):

- https://get.enterprisedb.com/postgresql/postgresql-17.7-1-windows-x64-binaries.zip
- https://download.osgeo.org/postgis/windows/pg17/postgis-bundle-pg17-3.7.0x64.zip

Or set `DATABASE_URL` to use another PostgreSQL server that has PostGIS.

## Experiments

    .venv\Scripts\python experiments.py --quick
    .venv\Scripts\python experiments.py

The first is a short trial. The second is the full run for the results chapter;
let it run with other heavy programs closed, because it measures time. Open
`results/report.html`. The tables are also saved as CSV and the charts as PNG.
Each full run replaces the previous one in `results/`. Add `--redraw` to remake the
report from the last run without repeating it (use it only on unchanged data).
