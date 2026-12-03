# gif-tte-site

The site runs GIF-TTE forecasts on the Python server. The repository includes the inference code for the unique2 checkpoints, including SubGNN, the route and tile encoders, and the model configuration. Each city checkpoint supplies the learned parameters. The site builds routes from the road network and uses the city bundle to align road IDs, load model inputs, and reproduce the time normalization.

## Set up the data

Place the assets in `assets/` at the repository root, or set `GIF_ASSETS_DIR` to an existing directory with the layout below. The example uses Beijing. Abakan and Omsk follow the same naming convention. The site detects the cities with a road network, so a Beijing-only deployment works.

```text
assets/
  roads/Beijing_road_network.geojson
  maps/beijing.mbtiles
  weights/Beijing.pt
  bundles/beijing/
    graph.npz
    road_ids.json
    graph/
      node_road_ids.json
      edge_list.txt
      subgraphs.pth
    trips/
      trips.npz
      schema.json
    visual/                              # if using precomputed image features
      regnet_embeddings.npy
      regnet_embeddings_crop_keys.npy
  rasters/beijing_new_r.mbtiles           # if computing image features on demand
  regnet_y_32gf-8db6d4b5.pth              # required with the raster
```

Copy the contents of the prepared city bundle together with any metadata and configuration files. The loader also accepts `trips.npz` and `schema.json` directly in the bundle directory. The vector basemap in `maps/` is for display. GIF-TTE reads the indexed RegNet embeddings, or computes the image features from the raster MBTiles and the local RegNet weights. Providing both lets the server fill gaps in a tile-based embeddings cache. The default raster settings use 384-pixel windows centered on zoom-16 tiles and RegNet-Y-32GF IMAGENET1K_V2. For comparisons with archived training metrics, use the original preparation bundle and its cached embeddings.

If existing files have different names or live in different directories, use the flags listed by `python -m application.app --help` or set individual environment variables. They include `GCT_BEIJING_GEOJSON`, `GCT_BEIJING_MBTILES`, `GIF_WEIGHTS_DIR`, `GIF_BUNDLES_DIR`, `GIF_RASTER_DIR`, and `GIF_REGNET_WEIGHTS`. You can also put these same keys in a local `site.local.json` at the repository root. Relative paths in that file are relative to the repository. Explicit flags and environment variables take precedence, and supplying an asset root with `--assets-dir` or `GIF_ASSETS_DIR` bypasses the local file.

## Run locally

Use Python 3.13 and run the commands from the repository root.

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r application/requirements-gif.txt
.\run.cmd
```

Linux or macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r application/requirements-gif.txt
.venv/bin/python -m application.app
```

Open [the route explorer](http://127.0.0.1:5100). The default port is 5100. Use the `PORT` environment variable, `--port`, or `run.cmd 5200` to choose another port.

The map displays the route and a speed-limit estimate while GIF-TTE prepares its forecast. Choose the weekday and time in the city’s local clock. The browser reuses each day’s chart for the selected route. Segment speed compares predicted speeds with the initial route average. Route attention shows route-token weights in amber, and tile attention shows the final map encoder layer’s CLS weights in blue. Select a segment to fit its tile, or hover over the route to highlight the segment. Drag the divider to resize the forecast panel.

## Run with Docker Compose

Use Docker with the Compose plugin and Linux containers. On Windows, start Docker Desktop and check that `docker version` shows both a client and a server. [Install Docker Desktop on Windows](https://docs.docker.com/desktop/setup/install/windows-install/).

From the repository root, place the data in `assets/` using the layout above and start the project.

```bash
docker compose up --build -d
```

The first build installs Python dependencies, including the CPU build of PyTorch and Waitress. The container runs the resulting image in the background. Compose mounts the data read-only at `/data`. Open the site at [localhost:5100](http://127.0.0.1:5100).

Set `GIF_ASSETS_HOST_DIR` to an absolute path on the Docker host if your assets are elsewhere. Set `GIF_WEB_PORT` to publish a different port, or set `GIF_BIND_HOST=0.0.0.0` to bind it to all IPv4 interfaces. These settings can also go in a local `.env` file next to `compose.yaml`. The mounted files must be readable by the container user. See [Docker's Compose variable documentation](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/).

Run `docker compose ps` to see the service status and port, `docker compose logs --tail 100 web` to inspect startup or prediction errors, and `docker compose down` to stop the service. Run `docker compose up --build -d` again after changing the code or dependencies.

For files spread across several drives, a machine-specific `compose.local.yaml` can override the bind mounts and set individual paths inside the container. Run it explicitly with `docker compose -f compose.yaml -f compose.local.yaml up --build -d`. Use the same pair of `-f` arguments for logs and shutdown.

## Verify before publishing

For a local setup with `compose.local.yaml`, run these commands from the repository root. For the standard asset layout, use the same commands with just `docker compose` in place of `docker compose -f compose.yaml -f compose.local.yaml`.

```powershell
docker compose -f compose.yaml -f compose.local.yaml config --quiet
docker compose -f compose.yaml -f compose.local.yaml up --build -d
docker compose -f compose.yaml -f compose.local.yaml ps
docker compose -f compose.yaml -f compose.local.yaml exec -T web python -m unittest application.tests.test_explain
```

In the browser, open a city, plan a route, and verify that the GIF-TTE forecast appears. Change the departure weekday and time, and check that road and tile attention populate on the route. With the Beijing bundle and the default port, this PowerShell request also checks a known route and its 48 half-hour predictions.

```powershell
$url = 'http://127.0.0.1:5100/explain/?city=beijing&start_point=39.9087,116.3856&end_point=39.9245,116.4030&day=1&offset=630&compact=1&curve=1'
$forecast = Invoke-RestMethod -Uri $url -TimeoutSec 120
if (-not $forecast.available -or $forecast.base -le 0 -or $forecast.curve.Count -ne 48) {
    throw 'GIF-TTE did not return the expected Beijing forecast.'
}
```

To verify the deployment configuration, stop the local service, put at least one complete city in the standard asset layout, and repeat the checks with only `compose.yaml`. The site starts with the cities present in the mounted asset directory.

## Publish the source repository

For a first commit, initialize Git in the project directory and stage the source and build files.

```bash
git init -b main
git add -- .gitignore .dockerignore Dockerfile compose.yaml README.md run.cmd application
git status --short
git diff --cached --stat
git diff --cached --name-only
```

Check that the staged list contains the application and model source plus the Docker files. The handoff consists of the repository and a separate copy of the city assets. Machine-specific files such as `.venv/`, `.env`, `site.local.json`, and `compose.local.yaml` stay local. Create an empty GitHub repository named `gif-tte-cite`, then replace `YOUR_ACCOUNT` with its owner.

```bash
git commit -m "Initial release of gif-tte-cite"
git remote add origin https://github.com/YOUR_ACCOUNT/gif-tte-cite.git
git remote -v
git push -u origin main
```

See [GitHub's guide to publishing local code](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

## Hand off for deployment

Share the repository and transfer the asset files separately. The Docker Compose commands above use the standard asset layout. A Python server with the requirements and assets installed can also serve the Flask factory `application.app:create_app`. For example, on a machine with the virtual environment activated, use a WSGI server such as Waitress.

```bash
python -m pip install waitress
waitress-serve --listen=0.0.0.0:5100 --call application.app:create_app
```

See the [Waitress command-line documentation](https://docs.pylonsproject.org/projects/waitress/en/stable/runner.html) for bind and port options.

To confirm the handoff, open a city, plan a route, and verify that the GIF-TTE forecast and attention views appear. A route outside model coverage can still show the speed-limit estimate.

## Checks

```bash
python -m unittest application.tests.test_explain
```
