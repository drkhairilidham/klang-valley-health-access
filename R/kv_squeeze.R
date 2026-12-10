# Klang Valley tiered E2SFCA + Squeeze Index in R  (reference version; NOT yet run - R was not available where this was built)
# Mirrors pipeline/kv_access.py + kv_summary.py. Packages: sf, dplyr, igraph, Matrix, spdep, h3jsr
library(sf); library(dplyr); library(igraph); library(Matrix); library(spdep)
d <- "data/"   # folder with the files listed below

# ---- 1. Zones: 56 Selangor DUNs + 11 KL parliaments + Putrajaya, with 2020 Census income ----
dun <- st_read(paste0(d, "electoral_1_dun.geojson")) |> filter(state == "Selangor") |> mutate(zone = dun)
par <- st_read(paste0(d, "electoral_0_parlimen.geojson")) |> filter(state %in% c("W.P. Kuala Lumpur", "W.P. Putrajaya")) |> mutate(zone = parlimen)
zones <- bind_rows(dun |> select(state, zone), par |> select(state, zone))
cen <- bind_rows(read.csv(paste0(d, "census_dun.csv")) |> filter(state == "Selangor") |> rename(zone = dun),
                 read.csv(paste0(d, "census_parlimen.csv")) |> filter(state %in% c("W.P. Kuala Lumpur","W.P. Putrajaya")) |> rename(zone = parlimen))
zones <- zones |> left_join(cen |> select(zone, population_total, income_median), by = "zone") |> st_transform(32647)
buffer <- st_buffer(st_union(zones), 15000)          # 15 km buffer against edge effects

# ---- 2. Road graph: the edge list exported by the Python pipeline (minutes off-peak and peak) ----
nodes <- read.csv(paste0(d, "kv_road_nodes.csv.gz"))   # node, lon, lat
edges <- read.csv(paste0(d, "kv_road_edges.csv.gz"))   # from, to, length_m, min_off, min_peak
g <- graph_from_data_frame(edges |> transmute(from = from + 1, to = to + 1, weight = min_off), directed = FALSE,
                           vertices = data.frame(name = nodes$node + 1))
nodes_sf <- st_as_sf(nodes, coords = c("lon","lat"), crs = 4326) |> st_transform(32647)

# ---- 3. Demand (population blocks) and supply (public clinics + private GPs) ----
pts <- read.csv(paste0(d, "kv_points.csv")) |> st_as_sf(coords = c("lon","lat"), crs = 4326) |> st_transform(32647)
fac <- read.csv(paste0(d, "kv_facilities.csv")) |> st_as_sf(coords = c("lon","lat"), crs = 4326) |> st_transform(32647)
fac$cap <- ifelse(fac$type == "Klinik Kesihatan", 6, 1)   # ASSUMED doctors per facility
pts$node <- st_nearest_feature(pts, nodes_sf); fac$node <- st_nearest_feature(fac, nodes_sf)
leg <- as.numeric(st_distance(pts, nodes_sf[pts$node, ], by_element = TRUE)) / 1000 / 10 * 60   # walk to road at 10 km/h

# Travel-time matrix facility x demand (minutes). ~3,300 x 18,000: fine in memory as a dense matrix of floats.
TT <- distances(g, v = fac$node, to = pts$node, weights = E(g)$weight)
TT <- sweep(TT, 2, leg, "+")

# ---- 4. E2SFCA with distance bands 0-10 / 10-20 / 20-30 min = 1 / 0.68 / 0.22 ----
W <- ifelse(TT <= 10, 1, ifelse(TT <= 20, 0.68, ifelse(TT <= 30, 0.22, 0)))
Rj <- fac$cap / pmax(as.vector(W %*% pts$pop), 1)                     # step 1: capacity / weighted demand
for (tier in c("public","private")) {
  r <- ifelse(fac$tier == tier, Rj, 0)
  pts[[paste0("a_", tier)]] <- as.vector(t(W) %*% r) * 1e4          # step 2: doctors per 10,000 people
}

# ---- 5. Squeeze Index by zone ----
p_panel <- 0      # share of private GP capacity on a subsidy panel (Tier 2 scenario)
z <- pts |> st_drop_geometry() |> filter(!is.na(zone)) |> group_by(zone) |>
  summarise(a_pub = weighted.mean(a_public, pop), a_pri = weighted.mean(a_private, pop))
zones <- zones |> left_join(z, by = "zone")
m_ref <- weighted.mean(zones$income_median, zones$population_total)
zones <- zones |> mutate(unprot  = 1 - (a_pub + p_panel * a_pri) / (a_pub + a_pri),
                         squeeze = unprot * m_ref / income_median)

# ---- 6. Clusters: Local Moran's I with queen contiguity (Putrajaya linked to nearest seat) ----
nb <- poly2nb(zones, queen = TRUE)
isl <- which(card(nb) == 0)
if (length(isl)) { k1 <- knn2nb(knearneigh(st_centroid(zones), k = 1)); for (i in isl) nb[[i]] <- k1[[i]] }
lw <- nb2listw(nb, style = "W", zero.policy = TRUE)
moran.test(zones$squeeze, lw)
lm <- localmoran_perm(zones$squeeze, lw, nsim = 999)
zones$lisa <- attr(lm, "quadr")$mean; zones$lisa[lm[, 5] >= 0.05] <- NA
plot(zones["squeeze"])
