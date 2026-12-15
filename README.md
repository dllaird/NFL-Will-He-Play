# Will He Play — NFL

Data for an NFL version of Will He Play: every player on an NFL practice report, his status on each practice
day of the week (did not practice / limited / full), his game status, and whether he then played.

The NBA model lives in the separate `Will-He-Play` project. This project builds the dataset, compares models
(`scripts/fit_models.py`, results in `results/`), and runs a site like the NBA one: this week's games, every
player on the practice report with his practice days, and for each player listed Questionable or Doubtful the
chance he plays.

## The site

Live at https://dllaird.github.io/NFL-Will-He-Play/ (published by `.github/workflows/site.yml`). To run it locally:

```
npm install && npm run build      # the page, into web/dist
python server.py                  # then open http://127.0.0.1:8502
```

Every 15 minutes the server reads each club's injury-report page for the week, refreshes the nflverse files and
ESPN's scores, and rescores (`willheplay/live.py`). Everyone on a club's practice report is on the board with a
chance he plays, from models for where the club is in its week:

| Stage | When | Who is scored | Main inputs |
|---|---|---|---|
| `day1` | after the club's first practice report | everyone on it | that day's practice status |
| `day2` | after its second | everyone on either report | both days and the change between them |
| `final` | once game statuses are out | Questionable / Doubtful | game status, final practice day, the whole week |

Every stage also uses the player's snap share and history, his record when on the practice report and after
weeks without practice, how often he has had rest days, experience x not practising (veterans are often given a
day off), the club's tendencies, the injury, position, and the schedule (short weeks, Thursday / Saturday /
Monday games, after a bye). Practice days are the club's own (Mon/Tue/Wed before a Thursday game, Thu/Fri/Sat
before a Monday game). Once statuses are out, players ruled Out move to the top of their club and players given
no status (expected to play) to the bottom. After the game each shows whether he played (nflverse snap counts,
usually the next day).

The Modeller tab looks up any player on the active roster of a club playing that week, starting from his actual
practice days and game status, and lets you change them to see the chance he plays. Every combination is scored
ahead of time with each update (`willheplay/modeller.py`; files in `data/live/modeller/`, served at `/api/modeller/`
and published as `site/modeller/`), using two more models: all three practice days with no game status yet
(`day3`), and players given no game status (`cleared`). Players off the report are scored with an unspecified
injury. `?tab=modeller&player=<gsis id>` opens a player directly.

The page offers three models at every stage: LightGBM (the default), a spline logistic regression and the
status alone (practice status so far, then game status). The accuracy shown next to each is from the held-out
2024-25 seasons once game statuses are out (every stage's is in `results/stage_metrics.csv`). Refit after
rebuilding the data:

```
cd scripts
python model_table.py && python fit_stage_models.py
```

`publish.py` and `.github/workflows/site.yml` publish the same board as a free GitHub Pages site, updated by
GitHub Actions, once the repository is public and Pages serves its gh-pages branch.

## The dataset

`data/nfl_player_weeks.csv` has one row per player per game week, 2015 to now.

| Column | Meaning |
|---|---|
| `season`, `week`, `game_type`, `gameday`, `team`, `opponent`, `home` | The game. Playoff weeks continue the count (19+). |
| `gsis_id`, `player`, `position`, `injury` | The player (NFL id from nflverse; blank if he could not be identified). |
| `practice_days` | The team's practice days found for that week, in order, e.g. `wed/thu/fri`. |
| `p1`, `p2`, `p3` | His status on each of those days: `DNP`, `LP`, `FP`, or blank (not listed that day). |
| `n_days`, `team_days` | Days with a status for him, and days found for his team. `team_days == 3` means the full week is there. |
| `daily_source` | Where the daily statuses came from (see below). Blank means no daily data was found. |
| `game_status_official`, `final_practice_official` | NFL.com's end-of-week record (via nflverse). |
| `game_status_scraped` | Game status as shown where the daily statuses were found. |
| `in_official` | 1 if he is on NFL.com's end-of-week list for that game. |
| `played`, `snaps_off`, `snaps_def`, `snaps_st` | 1 if he took at least one snap in the game (nflverse snap counts). Blank if the game has no snap counts yet or he could not be identified. |
| `played_match` | How he was found in the snap counts: `id`, `name`, or `none` (not in them: did not play). |

For modelling, start from rows with `team_days == 3` and a `played` value. `data/coverage_by_season.csv` and
`data/coverage_team_games.csv` say how much of each season that is.

## Where the daily statuses come from

NFL.com only keeps each player's last practice status of the week. The day-by-day reports are taken from
official team sources instead, best first:

1. `team_site`: each team site's injury-report page (`/team/injury-report/week/REG-N`). All three days, both
   clubs, but only for the current season.
2. `article_table`: tables in the team sites' own injury-report news articles.
3. `wayback`: Internet Archive copies of the team injury-report pages from past seasons.
4. `article_text`: the same articles where the report is a text list instead of a table (least reliable).

Every table is checked against NFL.com's end-of-week list for that game, which is also how the script tells
which club a table belongs to and which week an archived page shows.

## Run it

Needs Python 3.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
cd scripts
```

Weekly during the season, after the last practice report (team sites drop the season when it ends, so the
cached pages in `data/raw/team_pages` are the only copy):

```
python fetch_team_pages.py 2026 --refresh 15     # re-download week 15
python parse_team_pages.py 2026
python build_dataset.py
```

Rebuilding the history (slow; everything downloaded is cached in `data/raw` and never fetched twice):

```
python scan_sitemaps.py      # find report articles on the 32 team sites
python fetch_articles.py     # download them (about 9,300, an hour)
python parse_articles.py
python wayback_index.py      # list Internet Archive copies of the team pages
python fetch_wayback.py      # download copies for games still missing days (about 10 pages a minute)
python parse_wayback.py
python build_dataset.py
```

`data/reference/` holds the nflverse files (official injuries, schedule, snap counts, players); refresh the
current season's by deleting them and re-downloading from the nflverse-data releases.

## Layout

```
scripts/nflscrape.py        polite cached downloads, HTML table extraction, team list
scripts/reports.py          reads practice tables and text lists out of a page
scripts/fetch_*.py, parse_*.py, scan_sitemaps.py, wayback_index.py    one step each, as above
scripts/build_dataset.py    joins everything and adds the played label
scripts/model_table.py      the modelling table (inputs from willheplay/features.py)
scripts/check_data.py       integrity checks
scripts/fit_models.py       variable selection and model comparison -> results/
scripts/fit_stage_models.py the site's models for each stage of the week -> models/, results/stage_*
willheplay/                 inputs, models and the live board (shared by the scripts and the site)
server.py, publish.py, web/ the site
data/raw/                   cached pages (not in git, about 700 MB)
data/reference/             nflverse files and the list of candidate articles
```
