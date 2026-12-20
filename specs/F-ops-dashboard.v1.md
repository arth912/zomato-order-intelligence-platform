# Part F: OrderIQ Kitchen Console — a food-app style web dashboard over the served API and the project findings
Spec-ID: F-ops-dashboard        Version: 1        Status: Implemented
Supersedes: none
Brief: extension beyond Parts A–E (presentation layer; adds no new model)

## Intent
Give the project a browser front end that a reviewer can open and use without reading code: run the
saved ETA and cancellation models on an order, compare "what if" scenarios, ask the support assistant,
see the API's health, and read the headline findings of Parts B–E. It plays the same role as a
colleague's dashboard for the same brief, but with its own identity and layout, so nothing is copied:

| | Colleague's dashboard | OrderIQ Console (this spec) |
|---|---|---|
| Stack | Next.js app with a build step, images and mascots | plain HTML, CSS and JavaScript, no build, no images, no external requests |
| Look | white and red, brand logo and mascots, left sidebar | food-delivery app feel with its own palette: warm cream ground, tomato-red `#D23B1B` banner and buttons, green rating badges, dashed "coupon" stat tiles, lowercase `orderiq` wordmark in text |
| Layout | sidebar + card grid | delivery-app header (city picker, restaurant search, API status), round category icons as section navigation, restaurant cards, a checkout-style order form and an order-tracking style result |
| Name | product brand | "OrderIQ Kitchen Console" (the repo's own name; no third-party names, logos or brand colours copied) |
| Scenarios | one request per scenario | one `POST /predict/batch` call for all scenarios, shown as a delta table against the base order |

The approved look is the design mock-up "OrderIQ Console design" (food-app version, approved by the user on
2026-12-18). Because the repo is text only (PROJECT_RULES.md §5), the console is a handful of text files. Icons are inline
SVG paths inside the HTML/JS (no `.svg` files), fonts are the system stack (no web-font download), and every number on the
Insights page comes from a re-runnable script.

### Components
| File | Role |
|---|---|
| `dashboard/index.html` | single page: header, round section icons, sections Today, Check order, What-ifs, Help bot, Model report |
| `dashboard/styles.css` | theme tokens (CSS custom properties), components, responsive layout |
| `dashboard/app.js` | hash router, API client, forms, rendering; no dependencies |
| `dashboard/insights.json` | generated: offline findings and the restaurant list for the picker |
| `src/dashboard_data.py` | builds `insights.json` from repo files (experiment log, threshold file, data CSVs, saved models, report summary lines) |
| `scripts/build_dashboard_data.py` | thin wrapper; prints the number of findings and restaurants written |
| `app/main.py` | mounts `dashboard/` read-only at `/ui/`; optional CORS allow-list from `DASHBOARD_ORIGINS` |

### Data flow
```
repo files ─► src/dashboard_data.py ─► dashboard/insights.json ─► Insights, Overview, restaurant picker
browser form ─► POST /predict ─────────► ETA card + risk gauge (probability vs saved threshold)
base order + presets ─► POST /predict/batch ─► what-if delta table
question ─► POST /assist ─► answer, cited doc_id, refused flag
GET /health ─► status strip + System section (model versions, threshold)
```

## Requirements
- REQ-F-1: `dashboard/` holds only `index.html`, `styles.css`, `app.js` and `insights.json`; none contains an `http://` or `https://` URL, a `<script src>` or `<link href>` pointing outside the folder, or a reference to an image file, and `scripts/check_repo_policy.py` scans `.html`, `.css` and `.js` files for external URLs.
- REQ-F-2: `styles.css` defines the theme once as CSS custom properties in `:root` (`--bg`, `--surface`, `--line`, `--ink`, `--muted`, `--brand`, `--brand-ink`, `--ok`, `--warn`, `--risk`) and every colour in the rest of the file uses a token (no hex literal outside `:root`); fonts are a system stack with no `@font-face` or `@import`.
- REQ-F-3: Text pairs meet WCAG AA 4.5:1, checked by a test that parses the tokens: `--ink` and `--muted` on `--bg` and `--surface`; white on `--brand`, `--ok` and `--risk`; `--brand-ink`, `--ok`, `--warn` and `--risk` on `--surface`.
- REQ-F-4: The order form's fields, enumerations and bounds equal `app/schemas.py` `OrderRequest` (cities, weather, payment modes, promo, items 1–50, order value > 0 and ≤ 50,000, distance 0–50 or empty, rider load 0–20 or empty), checked by a test that reads the form's attributes and the Pydantic model.
- REQ-F-5: The console calls only `GET /health`, `POST /predict`, `POST /predict/batch` and `POST /assist` on one configurable API base (default: same origin); it renders server values as text (no `innerHTML` with response data) and shows the API's 422 field messages without echoing the request.
- REQ-F-6: The What-if section sends the base order plus up to 6 presets (heavy rain, dinner rush 20:00, late night 23:30, promo on, long distance 9 km, large order 12 items ₹2,400) in one `POST /predict/batch` call and shows each scenario's ETA and cancellation probability with its change from the base.
- REQ-F-7: `scripts/build_dashboard_data.py` writes `dashboard/insights.json` deterministically (same bytes on a second run) holding: ETA baseline and final test RMSE, cancellation threshold and its costs, segment count and sizes from `models/segment_pipeline.joblib` on `data/customers.csv`, anomaly F1, recommender RMSE, the Part E gate, latency and fairness summary lines, and the restaurant list (id, cuisine, rating, prep minutes, price tier); each figure carries its source file.
- REQ-F-8: Each figure in `insights.json` equals the value recomputed from its source in the test (experiment log row, threshold file, segment pipeline prediction counts, report summary line).
- REQ-F-9: `GET /ui/` on the API returns `index.html` with a `Content-Security-Policy` that allows scripts, styles and connections from `'self'` only (plus `DASHBOARD_ORIGINS` for `connect-src` when an external API base is configured); the existing `/health`, `/predict`, `/predict/batch` and `/assist` behaviour and tests are unchanged.
- REQ-F-10: CORS is off unless `DASHBOARD_ORIGINS` lists exact origins; a request from an unlisted origin gets no `Access-Control-Allow-Origin` header, and wildcards are rejected at startup.
- REQ-F-11: Prediction history is kept only in `sessionStorage` (cleared when the tab closes), holds model inputs and outputs only, and has a "Clear" button; nothing is sent anywhere except the API calls in REQ-F-5.
- REQ-F-12: A headless-browser smoke test (Playwright, skipped if Chromium is not installed) loads `/ui/` from a locally started API, opens "Check order", submits the default order and sees an ETA and a risk result with no console errors.

## Acceptance criteria
- `pytest -m part_f` passes; `scripts/check_specs.py` and `scripts/check_repo_policy.py` print OK.
- The full existing suite (`make test`) still passes with no change to Part A–E tests.
- Opening `/ui/` with the API running shows the console in the approved food-app look, and a default order returns an ETA and a cancellation result.
- Real command output for the above is pasted into `docs/verification_log.md`.

## Test mapping
| REQ | Test |
|---|---|
| REQ-F-1, REQ-F-5, REQ-F-11 | `tests/test_part_f_dashboard_static.py` |
| REQ-F-2, REQ-F-3 | `tests/test_part_f_theme.py` |
| REQ-F-4, REQ-F-6 | `tests/test_part_f_form_contract.py` |
| REQ-F-7, REQ-F-8 | `tests/test_part_f_insights.py` |
| REQ-F-9, REQ-F-10 | `tests/test_part_f_serving.py` |
| REQ-F-12 | `tests/test_part_f_browser.py` |

## Security & data-protection notes
- The console sends only model inputs (no customer, order or contact fields exist in the schema); the API still logs only pseudonymised, redacted records (REQ-E-6).
- No third-party scripts, fonts, analytics or CDNs; a strict CSP blocks anything not from the same origin.
- Responses are written with `textContent`, so assistant text cannot inject markup.
- `insights.json` holds aggregate figures and the synthetic restaurant table only; no customer rows or IDs.
- CORS is opt-in by exact origin, never `*`.

## Out of scope
- Hosting or deploying the console or the API to a public URL (the folder is static and can be hosted anywhere the user chooses; that step is the user's).
- Live drift, anomaly or recommendation endpoints (shown as offline findings only).
- Login, user accounts, or any server-side storage of history.
- New models or changes to Part A–E metrics.
