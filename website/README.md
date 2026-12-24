# DHIR website

This is the Zola source for [DHIR](https://johnmaxrin.github.io/avial/).
The walkthrough uses the compiler's [matrix multiplication test](https://github.com/johnmaxrin/avial/blob/main/tests/linalg/handwritten/matmul_odd.mlir) and [mixed cluster configuration](https://github.com/johnmaxrin/avial/blob/main/tests/configs/system_config_3_hetero.json).
The example's expected output comes from its C driver.

## Preview

Install [Zola](https://www.getzola.org/documentation/getting-started/installation/) (tested with 0.21.0) and Python 3.
From this directory, run the following commands.

```sh
python3 scripts/package-source.py
zola serve
```

## Publish

The repository's `gh-pages` branch contains the editable `website/` source and the generated site at its root.
In a checkout of that branch, edit the files under `website/`, then run these commands from the branch root.

```sh
bash website/scripts/build.sh
git status --short
```

Check the generated changes, commit them and push to `gh-pages`. GitHub Pages serves the root of that branch.
The script builds into `website/public/` and copies only the site's output files. The source ZIP excludes build artifacts.

## Refresh contributors and stars

The header star count and contributor list are fetched directly from the public GitHub API on each page load, with a static snapshot as a fallback if the API is unavailable or rate-limited. The live list uses saved names and avatars for known contributors and displays new contributors by their GitHub usernames until the refresh workflow fetches their full profiles. The first 100 contributors require just one list request, without individual profile lookups. GitHub may cache contributor data. To refresh the profiles, avatars and stars manually, run:

```sh
python3 scripts/update-contributors.py
```

The GitHub Pages refresh workflow updates this snapshot on pushes to main, on the first day of each month, and on manual request, deploying if the data changes. The website can be built offline using the checked-in snapshot. An optional `GITHUB_TOKEN` environment variable raises the API rate limit.

## Files

- `content/_index.md` contains the introduction.
- `templates/index.html` defines the page, walkthrough and diagrams.
- `data/` holds the configuration, MLIR and commands.
- `static/` contains the stylesheet and JavaScript.
