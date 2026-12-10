# Clinics everywhere, care that costs: the Klang Valley squeeze

Live map: https://drkhairilidham.github.io/klang-valley-health-access/

An interactive map of GP access in Selangor, Kuala Lumpur and Putrajaya. It splits GP supply by who pays (public clinics, subsidised panel GPs, private GPs), measures access to each with the enhanced two-step floating catchment area method (E2SFCA) over the road network, and combines the result with constituency household income into a **Squeeze Index**: where most nearby care is private, in places where incomes are lower.

- 68 areas: 56 Selangor state constituencies (DUN), 11 Kuala Lumpur parliamentary seats, Putrajaya
- Off-peak and (assumed) peak-hour travel times; 15 km buffer beyond the state boundary to avoid edge effects
- `index.html` + `data/` — the web page (MapLibre GL JS, H3). `pipeline/` — Python analysis. `R/` — the same analysis in R (not yet tested).

**Data:** DOSM data-open (boundaries, 2020 Census by constituency, CC BY 4.0); Ministry of Health Malaysia data-resources-public (public facilities, bed use); Overture Maps places and transportation themes (private clinics, roads; OpenStreetMap-derived, ODbL); Meta/CIESIN High Resolution Settlement Layer (population).

**Limits:** subsidy-panel locations (Iltizam Selangor Sihat, PeKa B40) are not open data, so Tier 2 is a scenario slider. Private clinic locations come from a points-of-interest database and are approximate. Peak-hour speeds are assumptions. See the Assumptions section on the page.

Views are personal and do not represent the Ministry of Health Malaysia.
