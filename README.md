# ReLIFE Forecasting Service API

API for a simplified building thermal simulation and EPC generation.

## Required Functionality

1. Load a dictionary of geometric/thermal building data
2. Get (and load) a dictionary for the associated plant
3. Thermally simulate the building using weather data EPW
4. Export the results in CSV
5. Generate an EPC (energy class) with default input

> [!NOTE]
> This is an example workflow. All content and API names will be different after the integration of the pybuilding library.

## Local Run

1. Create a virtualenv and install the packages:

   ```bash
   pip install fastapi uvicorn "pydantic>=2" pandas python-multipart
   ```

2. Run the server:

   ```bash
   uvicorn app:app --reload
   ```

3. Open the interactive OpenAPI documentation:
   http://127.0.0.1:8000/docs

## Typical Workflow

- `POST /project` → create a project_id
- `PUT /project/{id}/building` → load the building dictionary
- `GET /plant/template` → get the plant template
- `PUT /project/{id}/plant` → load the plant dictionary
- `POST /project/{id}/simulate` (multipart with file=EPW) → run the simulation
- `GET /project/{id}/results.csv` → download the results CSV
- `GET /project/{id}/epc` → get the EPC based on default input

## Archetype floor area (`floor_area`)

The archetype endpoints `POST /building`, `POST /simulate`, `POST /ecm_application` and
`POST /ecm_application/report` accept an optional `floor_area` query parameter (m², > 0).

- Omitted, or equal to the archetype's `building.net_floor_area`: the archetype is used unchanged.
- Different from the archetype value: the BUI is rescaled with
  `scale_bui_floor_area()` (`routes/forecasting_service_functions.py`) before use.
  The archetype stored in `BUILDING_ARCHETYPES` is never modified.
- Ignored when `archetype=false` (custom BUIs are used as sent).

The building keeps the same footprint shape, `height` and `n_floors`. With
`k = floor_area / archetype_floor_area` and `s = sqrt(k)`:

| BUI field | Change |
|---|---|
| `building.net_floor_area` | set to `floor_area` |
| roof and slab-to-ground `area` | x k |
| `building.exposed_perimeter` | x s |
| opaque vertical walls `area` | x s (perimeter x unchanged height) |
| windows `area` and `width` | x s (same window-to-wall ratio) |
| `system_capacities` (heating, cooling) | x k |
| volume (floor area x height) | x k, follows from the above |

Walls and windows grow more slowly than the floor area, so the envelope per m² decreases and
energy needs per m² drop for larger buildings. U-values, orientations, setpoints and
`height` are not changed. Example:

```
POST /simulate?archetype=true&category=Single Family House&country=Austria&name=SFH_1946_1969&floor_area=187.5&weather_source=pvgis
```

Responses of `POST /building` return the rescaled BUI, so it can be inspected before simulating.

Ready-made comparison (archetype as stored vs. modified floor area) against a running API:

```
uv run uvicorn relife_forecasting.main:app --port 8000
python scripts/run_floor_area_comparison.py                       # PVGIS weather, floor_area=187.5
python scripts/run_floor_area_comparison.py --floor-area 160 --weather epw \
    --epw src/relife_forecasting/epw_weather/GRC_Athens.167160_IWEC.epw
```

See [scripts/run_floor_area_comparison.py](scripts/run_floor_area_comparison.py).

## Simulation library and Sankey

The service uses `pybuildingenergy==2.1.0`. The ISO 52016 Sankey diagram is never generated:
`run_iso52016_simulation` always calls the library with `sankey_graph=False`.

## Technology Stack

- **Python 3+**: Core programming language
- **FastAPI**: Web framework for building APIs with automatic OpenAPI documentation
- **Uvicorn**: ASGI server for running the FastAPI application
- **Pydantic**: Data validation and settings management using Python type annotations
- **Supabase**: Backend-as-a-Service providing database operations and storage
- **Keycloak**: Identity and access management for authentication and authorization
- **HTTPX**: HTTP client library for making requests
- **Rich**: Terminal output formatting and styling
- **Pytest**: Testing framework with async support

## Configuration

All configuration is driven by environment variables:

| Category     | Variable                 | Description                                       | Default Value                                        |
| ------------ | ------------------------ | ------------------------------------------------- | ---------------------------------------------------- |
| **Server**   | `API_HOST`               | Host address for the API server                   | `0.0.0.0`                                            |
|              | `API_PORT`               | Port for the API server                           | `9090`                                               |
| **Supabase** | `SUPABASE_URL`           | URL of the Supabase instance                      | -                                                    |
|              | `SUPABASE_KEY`           | Service role key with admin privileges            | -                                                    |
| **Keycloak** | `KEYCLOAK_CLIENT_ID`     | Client ID for the application in Keycloak         | -                                                    |
|              | `KEYCLOAK_CLIENT_SECRET` | Client secret for the application in Keycloak     | -                                                    |
|              | `KEYCLOAK_REALM_URL`     | Base URL of the Keycloak realm for authentication | `https://relife-identity.test.ctic.es/realms/relife` |
| **Roles**    | `ADMIN_ROLE_NAME`        | Name of the admin role used for permission checks | `relife_admin`                                       |
| **Storage**  | `BUCKET_NAME`            | Name of the default storage bucket in Supabase    | `default_relife_bucket`                              |

> [!WARNING]
>
> - The `SUPABASE_KEY` uses the service role key that bypasses Row Level Security (RLS) policies. This should **never** be exposed to clients.
> - `KEYCLOAK_CLIENT_SECRET` is sensitive and should be properly secured in production environments.

## Authentication Integration Validation

This template includes a validation script to test authentication integration with remote Supabase and Keycloak instances. This tool helps you verify your configuration and troubleshoot authentication issues.

### Usage

```bash
uv run validate-supabase --email <your-email> --auth-method <method>
```

### Authentication Methods

| Method            | Description                                                    | Use Case                                    |
| ----------------- | -------------------------------------------------------------- | ------------------------------------------- |
| `supabase`        | Email/password authentication via Supabase                     | Testing direct Supabase user authentication |
| `keycloak-user`   | Username/password via Keycloak (Resource Owner Password Grant) | Testing Keycloak user credentials           |
| `keycloak-client` | Client credentials via Keycloak (Client Credentials Grant)     | Testing service-to-service authentication   |

### Validation Process

The script performs an end-to-end authentication validation:

1. **Authentication**: Authenticate using the specified method and credentials
2. **Server Startup**: Launches a temporary API server instance
3. **Endpoint Verification**: Tests the `/whoami` endpoint with the obtained token
4. **User Information**: Displays authenticated user details and associated roles
5. **Cleanup**: Automatically shuts down the temporary server
