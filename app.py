import datetime as dt

import numpy as np
import pandas as pd
import requests
import scipy.stats as stats
import streamlit as st

# Set page configuration
st.set_page_config(
    page_title="NHL Shots on Goal Prop Projector & +EV Finder",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

WEB = "https://api-web.nhle.com/v1"
STATS = "https://api.nhle.com/stats/rest/en"


# -----------------------------------------------------------------------------
# 1. DATA FETCHING & CACHING
#    Every fetcher RAISES on failure (st.cache_data does not cache exceptions),
#    and the main script turns a failure into a visible error instead of
#    silently falling back to fake numbers.
# -----------------------------------------------------------------------------
def current_season_id(today=None):
    today = today or dt.date.today()
    start = today.year if today.month >= 9 else today.year - 1
    return f"{start}{start + 1}"


def _get_json(url, timeout=8):
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "nhl-sog-props-app"})
    r.raise_for_status()
    return r.json()


def toi_minutes(toi):
    """'MM:SS' -> float minutes. Returns NaN if missing/unparseable."""
    try:
        m, s = str(toi).split(":")
        return int(m) + int(s) / 60.0
    except Exception:
        return float("nan")


@st.cache_data(ttl=3600)
def fetch_teams():
    data = _get_json(f"{WEB}/standings/now")
    rows = []
    for t in data.get("standings", []):
        rows.append({
            "abbrev": t["teamAbbrev"]["default"],
            "name": t.get("teamName", {}).get("default", ""),
            "gp": int(t.get("gamesPlayed", 0) or 0),
        })
    if len(rows) < 30:
        raise ValueError(f"Standings returned only {len(rows)} teams; expected ~32.")
    return pd.DataFrame(rows).sort_values("abbrev").reset_index(drop=True)


def _prev_season_id(season_id):
    start = int(str(season_id)[:4]) - 1
    return f"{start}{start + 1}"


@st.cache_data(ttl=3600)
def fetch_team_shot_rates(season_id):
    """Team shots for / against per game (NHL stats API).
    Params are passed via requests (proper encoding) with explicit paging.
    The stats API now requires a season RANGE (gameTypeId=2 and seasonId<=X and seasonId>=X, in that order); exact seasonId=X returns "Unsupported request (SEASON)".
    The error body is included in the exception so failures are diagnosable."""
    r = requests.get(
        f"{STATS}/team/summary",
        params={"limit": -1, "start": 0, "cayenneExp": f"gameTypeId=2 and seasonId<={season_id} and seasonId>={season_id}"},
        timeout=8, headers={"User-Agent": "nhl-sog-props-app"})
    if not r.ok:
        raise ValueError(f"HTTP {r.status_code} for season {season_id}: {r.text[:200]}")
    data = r.json().get("data", [])
    rows = [{"name": d["teamFullName"], "sf": float(d["shotsForPerGame"]), "sa": float(d["shotsAgainstPerGame"])}
            for d in data]
    if len(rows) < 30:
        raise ValueError(f"Team shot table returned only {len(rows)} teams for season {season_id}.")
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600)
def fetch_team_sa_from_clubstats(abbrevs_gp):
    """Fallback: team shots-against per game = sum of goalies' shotsAgainst / team GP,
    from the same api-web endpoint the roster fetch uses. abbrevs_gp: tuple of (abbrev, team_gp)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        ab, gp = item
        data = _get_json(f"{WEB}/club-stats/{ab}/now")
        sa = sum(float(g.get("shotsAgainst", 0) or 0) for g in data.get("goalies", []))
        return {"abbrev": ab, "sa": sa / gp if gp and sa > 0 else float("nan")}

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, abbrevs_gp))
    df = pd.DataFrame(rows)
    if df["sa"].notna().sum() < 30:
        raise ValueError("Club-stats fallback produced shots-against for fewer than 30 teams.")
    return df.set_index("abbrev")


@st.cache_data(ttl=3600)
def fetch_club_skaters(team):
    data = _get_json(f"{WEB}/club-stats/{team}/now")
    rows = []
    for s in data.get("skaters", []):
        gp = s.get("gamesPlayed", 0)
        if gp and gp > 0:
            rows.append({
                "id": int(s["playerId"]),
                "name": f"{s['firstName']['default']} {s['lastName']['default']}",
                "pos": s.get("positionCode", ""),
                "gp": int(gp),
                "shots": int(s.get("shots", 0)),
            })
    if not rows:
        raise ValueError(f"No skaters returned for {team}.")
    df = pd.DataFrame(rows)
    df["spg"] = df["shots"] / df["gp"]
    df["group"] = np.where(df["pos"] == "D", "D", "F")
    return df.sort_values("spg", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=900)
def fetch_game_log(player_id):
    data = _get_json(f"{WEB}/player/{player_id}/game-log/now")
    rows = []
    for g in data.get("gameLog", []):
        rows.append({
            "date": g["gameDate"],
            "opp": g.get("opponentAbbrev", ""),
            "home": g.get("homeRoadFlag") == "H",
            "shots": int(g["shots"]),
            "toi": toi_minutes(g.get("toi")),
        })
    if not rows:
        raise ValueError("Empty game log for this player.")
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# -----------------------------------------------------------------------------
# 2. MODEL & HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def project_mean(shots, group_prior, recent_n, recent_weight, prior_games):
    """Blend season + recent form, then shrink toward the positional prior.

    Returns (season_avg, recent_avg, blended, shrunk).
    """
    shots = np.asarray(shots, dtype=float)
    n = len(shots)
    season = shots.mean()
    recent = shots[-recent_n:].mean()
    blended = (1 - recent_weight) * season + recent_weight * recent
    shrunk = (n * blended + prior_games * group_prior) / (n + prior_games)
    return season, recent, blended, shrunk


def estimate_dispersion(shots, r_prior=15.0, prior_weight=10.0):
    """Negative-binomial size parameter r (var = mu + mu^2 / r), shrunk to a prior.

    Heuristic: method-of-moments on the player's own log, clipped, then blended
    with a generic prior. Larger r = closer to Poisson. Uncalibrated.
    """
    shots = np.asarray(shots, dtype=float)
    n = len(shots)
    if n < 5:
        return r_prior
    m = shots.mean()
    var = shots.var(ddof=1)
    r_obs = m ** 2 / (var - m) if var > m * 1.0001 else 50.0
    r_obs = float(np.clip(r_obs, 2.0, 50.0))
    return (n * r_obs + prior_weight * r_prior) / (n + prior_weight)


def sog_dist(mu, r):
    return stats.nbinom(r, r / (r + mu))


def prop_probs(mu, r, line):
    """(P(over), P(under), P(push)) for a shots line. Half-point lines never push."""
    dist = sog_dist(mu, r)
    if abs(line - round(line)) < 1e-9:
        k = int(round(line))
        return float(dist.sf(k)), float(dist.cdf(k - 1)), float(dist.pmf(k))
    k = int(np.floor(line))
    return float(dist.sf(k)), float(dist.cdf(k)), 0.0


def profit_per_100(american_odds):
    if american_odds < 0:
        return 100 / (-american_odds / 100)
    return american_odds


def calc_ev(p_win, p_loss, american_odds):
    """Expected profit in dollars per $100 staked (equals EV in %). Pushes refund."""
    return p_win * profit_per_100(american_odds) - p_loss * 100


def kelly_criterion(p_win, p_loss, american_odds, fraction=0.25, cap_pct=None):
    """Fractional Kelly (% of bankroll), correct for a push outcome."""
    b = profit_per_100(american_odds) / 100.0
    decided = p_win + p_loss
    if decided <= 0:
        return 0.0
    f = (b * p_win - p_loss) / (b * decided)
    stake = max(0.0, f * fraction * 100)
    if cap_pct is not None:
        stake = min(stake, cap_pct)
    return stake


def prob_to_american(p):
    p = min(max(p, 0.001), 0.999)
    if p >= 0.5:
        return int(round(-100 * (p / (1 - p))))
    return int(round(100 * ((1 - p) / p)))


def implied_prob(american_odds):
    if american_odds < 0:
        return -american_odds / (-american_odds + 100)
    return 100 / (american_odds + 100)


# -----------------------------------------------------------------------------
# 3. LOAD DATA (hard stop on failure; no fake fallback numbers)
# -----------------------------------------------------------------------------
try:
    teams_df = fetch_teams()
except Exception as e:
    st.error(
        "🚨 **Could not load NHL team data, so the app is disabled.** "
        f"Error: `{type(e).__name__}: {e}`"
    )
    st.stop()

season_id = current_season_id()
shot_rates = None
rate_warning = None
rates, used_season, errs = None, season_id, []
for sid in (season_id, _prev_season_id(season_id)):
    try:
        rates = fetch_team_shot_rates(sid)
        used_season = sid
        break
    except Exception as e:
        errs.append(f"{sid}: {type(e).__name__}: {e}")
if rates is not None:
    merged = teams_df.merge(rates, on="name", how="left")
    missing = merged[merged["sa"].isna()]["abbrev"].tolist()
    shot_rates = merged.set_index("abbrev")
    if missing:
        rate_warning = f"No shot-rate match for: {', '.join(missing)}. Opponent factor = 1.00 for those teams."
    elif used_season != season_id:
        rate_warning = (
            f"ℹ️ Current-season team shot rates are unavailable from the NHL stats API, so opponent "
            f"adjustment uses last season ({used_season[:4]}-{used_season[4:]}) rates. Error: `{errs[0]}`")
else:
    try:
        shot_rates = fetch_team_sa_from_clubstats(tuple(zip(teams_df["abbrev"], teams_df["gp"])))
        rate_warning = (
            "ℹ️ NHL stats API rejected the team shot-rate request, so shots-against per game is computed "
            "from current-season goalie totals (api-web). Stats API errors: " + " | ".join(f"`{x}`" for x in errs))
    except Exception as e:
        rate_warning = (
            "⚠️ Opponent shot-rate data failed to load, so the opponent adjustment is OFF (factor = 1.00). "
            "Errors: " + " | ".join(f"`{x}`" for x in errs + [f"clubstats: {type(e).__name__}: {e}"]))

# -----------------------------------------------------------------------------
# 4. SIDEBAR CONTROLS & INPUTS
# -----------------------------------------------------------------------------
st.sidebar.header("🎯 Player & Matchup")
team_list = list(teams_df["abbrev"])
team_default = team_list.index("TOR") if "TOR" in team_list else 0
opp_default = team_list.index("BOS") if "BOS" in team_list else min(1, len(team_list) - 1)

player_team = st.sidebar.selectbox("Player's Team", team_list, index=team_default, key="player_team")
opp_team = st.sidebar.selectbox("Opponent", team_list, index=opp_default, key="opp_team")

if player_team == opp_team:
    st.error("Please select two different teams.")
    st.stop()

try:
    roster = fetch_club_skaters(player_team)
except Exception as e:
    st.error(f"🚨 **Could not load the {player_team} roster.** Error: `{type(e).__name__}: {e}`")
    st.stop()

labels = {int(r.id): f"{r['name']} ({r.pos}) | {r.spg:.2f} SOG/gm | {r.gp} GP" for _, r in roster.iterrows()}
player_id = st.sidebar.selectbox("Player", list(labels.keys()), index=0, format_func=lambda i: labels[i], key="player_id")
player_row = roster[roster["id"] == player_id].iloc[0]

try:
    log = fetch_game_log(int(player_id))
except Exception as e:
    st.error(f"🚨 **Could not load the game log for {player_row['name']}.** Error: `{type(e).__name__}: {e}`")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("💰 Sportsbook Market")
line = st.sidebar.number_input("SOG Line", min_value=0.5, value=2.5, step=0.5, key="line")
col_o1, col_o2 = st.sidebar.columns(2)
with col_o1:
    over_odds = st.number_input("Over Odds", value=-120, step=5, key="over_odds")
with col_o2:
    under_odds = st.number_input("Under Odds", value=+100, step=5, key="under_odds")

for _label, _odds in (("Over", over_odds), ("Under", under_odds)):
    if -100 < _odds < 100:
        st.error(f"Invalid American odds for the {_label}: {_odds:+d}. Odds must be +100 or higher, or -100 or lower.")
        st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Model Settings (uncalibrated)")
recent_n = st.sidebar.slider("Recent-form window (games)", 3, 20, 10, 1, key="recent_n")
recent_weight = st.sidebar.slider("Weight on recent form", 0.0, 1.0, 0.35, 0.05, key="recent_weight")
prior_games = st.sidebar.slider("Shrink toward positional average (pseudo-games)", 0, 30, 8, 1, key="prior_games")
opp_weight = st.sidebar.slider("Opponent shot-rate weight", 0.0, 1.0, 0.5, 0.05, key="opp_weight")
manual_override = st.sidebar.checkbox("Override opponent factor manually", value=False, key="opp_override_on")
manual_opp_factor = st.sidebar.number_input("Manual opponent factor", min_value=0.5, max_value=1.5, value=1.00, step=0.01, key="opp_override_val")
toi_override = st.sidebar.number_input("Projected TOI override (min, 0 = off)", min_value=0.0, max_value=40.0, value=0.0, step=0.5, key="toi_override")
manual_adj = st.sidebar.slider("Manual adjustment (%) for lineup / game-script news", -30, 30, 0, 1, key="manual_adj")

st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Bet Sizing & Filters")
min_edge = st.sidebar.slider("Minimum EV to flag as value (%)", 0.0, 10.0, 3.0, 0.5, key="min_edge")
bankroll = st.sidebar.number_input("Bankroll ($)", min_value=0.0, value=1000.0, step=100.0, key="bankroll")
kelly_frac = st.sidebar.slider("Kelly fraction", 0.05, 1.0, 0.25, 0.05, key="kelly_frac")
stake_cap = st.sidebar.slider("Max stake (% of bankroll)", 0.5, 5.0, 2.0, 0.5, key="stake_cap")

# -----------------------------------------------------------------------------
# 5. PROJECTION ENGINE
# -----------------------------------------------------------------------------
shots_hist = log["shots"].to_numpy(dtype=float)
n_games = len(shots_hist)

same_group = roster[(roster["group"] == player_row["group"]) & (roster["gp"] >= 10)]
pool = same_group if len(same_group) else roster
group_prior = pool["shots"].sum() / pool["gp"].sum()

season_avg, recent_avg, blended, shrunk = project_mean(shots_hist, group_prior, recent_n, recent_weight, prior_games)

# Opponent factor: opponent shots-against per game relative to league average, dampened
opp_factor = 1.0
opp_note = "Off (no data)"
if manual_override:
    opp_factor = float(manual_opp_factor)
    opp_note = "Manual"
elif shot_rates is not None and opp_team in shot_rates.index and not np.isnan(shot_rates.loc[opp_team, "sa"]):
    lg_sa = shot_rates["sa"].mean()
    opp_factor = float((shot_rates.loc[opp_team, "sa"] / lg_sa) ** opp_weight)
    opp_note = f"{shot_rates.loc[opp_team, 'sa']:.1f} SA/gm vs league {lg_sa:.1f}"

# TOI override scales by projected TOI relative to the player's recent average TOI
recent_toi = float(np.nanmean(log["toi"].tail(recent_n))) if log["toi"].notna().any() else float("nan")
toi_factor = 1.0
if toi_override > 0 and not np.isnan(recent_toi) and recent_toi > 0:
    toi_factor = toi_override / recent_toi

adj_factor = 1 + manual_adj / 100.0
mu = float(shrunk * opp_factor * toi_factor * adj_factor)
r = estimate_dispersion(shots_hist)

p_over, p_under, p_push = prop_probs(mu, r, line)
ev_over = calc_ev(p_over, p_under, over_odds)
ev_under = calc_ev(p_under, p_over, under_odds)
kelly_over = kelly_criterion(p_over, p_under, over_odds, kelly_frac, stake_cap)
kelly_under = kelly_criterion(p_under, p_over, under_odds, kelly_frac, stake_cap)

imp_over, imp_under = implied_prob(over_odds), implied_prob(under_odds)
overround = imp_over + imp_under
vig_pct = (overround - 1) * 100
nv_over, nv_under = imp_over / overround, imp_under / overround

# -----------------------------------------------------------------------------
# 6. MAIN DASHBOARD DISPLAY
# -----------------------------------------------------------------------------
st.title("🎯 NHL Shots on Goal Prop Projector & +EV Finder")
st.markdown(f"### {player_row['name']} ({player_team}) vs **{opp_team}** | Line: **{line:g}** shots")

if rate_warning:
    st.warning(rate_warning)
if n_games < 10:
    st.warning(f"Only {n_games} games in this player's log. Projection leans heavily on the positional prior.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Projected SOG (mean)", f"{mu:.2f}", delta=f"Season {season_avg:.2f} | Last {min(recent_n, n_games)}: {recent_avg:.2f}", delta_color="off")
c2.metric(f"P(Over {line:g})", f"{p_over*100:.1f}%", delta=f"Fair odds: {prob_to_american(p_over / max(p_over + p_under, 1e-9)):+d}", delta_color="off")
c3.metric(f"P(Under {line:g})", f"{p_under*100:.1f}%", delta=f"Fair odds: {prob_to_american(p_under / max(p_over + p_under, 1e-9)):+d}", delta_color="off")
c4.metric("P(Push)", f"{p_push*100:.1f}%")

st.markdown("---")
st.subheader("🔧 Projection Breakdown")
breakdown = pd.DataFrame([
    {"Step": "Season average (games in log)", "Value": f"{season_avg:.2f}", "Note": f"{n_games} games"},
    {"Step": f"Last {min(recent_n, n_games)} games", "Value": f"{recent_avg:.2f}", "Note": f"weight {recent_weight:.2f}"},
    {"Step": "Blended (season + recent)", "Value": f"{blended:.2f}", "Note": ""},
    {"Step": f"Positional prior ({player_row['group']} on {player_team})", "Value": f"{group_prior:.2f}", "Note": f"{prior_games} pseudo-games"},
    {"Step": "After shrinkage", "Value": f"{shrunk:.2f}", "Note": ""},
    {"Step": "Opponent factor", "Value": f"x{opp_factor:.3f}", "Note": opp_note},
    {"Step": "TOI factor", "Value": f"x{toi_factor:.3f}", "Note": ("recent TOI " + (f"{recent_toi:.1f} min" if not np.isnan(recent_toi) else "n/a"))},
    {"Step": "Manual adjustment", "Value": f"x{adj_factor:.2f}", "Note": ""},
    {"Step": "Projected mean SOG", "Value": f"{mu:.2f}", "Note": f"NB dispersion r = {r:.1f}"},
])
st.dataframe(breakdown, use_container_width=True, hide_index=True)

st.subheader("📈 Over / Under & +EV Edge Analysis")
summary_df = pd.DataFrame([
    {
        "Side": f"Over {line:g}",
        "Model Prob": f"{p_over*100:.1f}%",
        "Fair Odds": f"{prob_to_american(p_over / max(p_over + p_under, 1e-9)):+d}",
        "Market Odds": f"{over_odds:+d}",
        "Market Implied %": f"{imp_over*100:.1f}%",
        "No-Vig Market %": f"{nv_over*100:.1f}%",
        "Model vs No-Vig": f"{(p_over - nv_over)*100:+.1f} pts",
        "Expected Value (+EV)": f"{ev_over:+.2f}%",
        "Kelly Stake": f"{kelly_over:.2f}% (${bankroll * kelly_over / 100:,.2f})",
    },
    {
        "Side": f"Under {line:g}",
        "Model Prob": f"{p_under*100:.1f}%",
        "Fair Odds": f"{prob_to_american(p_under / max(p_over + p_under, 1e-9)):+d}",
        "Market Odds": f"{under_odds:+d}",
        "Market Implied %": f"{imp_under*100:.1f}%",
        "No-Vig Market %": f"{nv_under*100:.1f}%",
        "Model vs No-Vig": f"{(p_under - nv_under)*100:+.1f} pts",
        "Expected Value (+EV)": f"{ev_under:+.2f}%",
        "Kelly Stake": f"{kelly_under:.2f}% (${bankroll * kelly_under / 100:,.2f})",
    },
])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
st.caption(
    f"Book vig on this market: **{vig_pct:.1f}%**. Kelly is fractional ({kelly_frac:.2f}x), capped at {stake_cap:.1f}% of bankroll, "
    "and accounts for pushes on whole-number lines. The model uses shot history, a positional prior and opponent shots against only. "
    "It does NOT know line combos, power-play time, confirmed lineups, injuries or game script. Check those yourself "
    "(use the TOI and manual-adjustment controls) and treat large edges as a prompt to check the model, not a bet signal."
)

flagged = False
for side, ev, kel, odds in (("Over", ev_over, kelly_over, over_odds), ("Under", ev_under, kelly_under, under_odds)):
    if ev >= min_edge and ev > 0:
        flagged = True
        st.success(f"🎯 **VALUE FOUND!** {player_row['name']} {side} {line:g} has a **{ev:+.2f}% Expected Value** at {odds:+d}. Suggested stake: **{kel:.2f}% of bankroll (${bankroll * kel / 100:,.2f})**.")
if not flagged:
    if ev_over > 0 or ev_under > 0:
        st.info(f"ℹ️ A positive edge exists but it is below your {min_edge:.1f}% minimum threshold, so it is not flagged.")
    else:
        st.info("ℹ️ No positive expected value (+EV) edge found at the given sportsbook lines.")

st.markdown("---")
left, right = st.columns(2)
with left:
    st.subheader("📊 Projected SOG Distribution")
    dist = sog_dist(mu, r)
    ks = np.arange(0, 11)
    dist_df = pd.DataFrame({
        "Shots": ks,
        "P(exactly)": [float(dist.pmf(k)) for k in ks],
        "P(at least)": [float(dist.sf(k - 1)) for k in ks],
    })
    st.bar_chart(dist_df.set_index("Shots")[["P(exactly)"]])
    show = dist_df.copy()
    show["P(exactly)"] = show["P(exactly)"].map(lambda x: f"{x*100:.1f}%")
    show["P(at least)"] = show["P(at least)"].map(lambda x: f"{x*100:.1f}%")
    st.dataframe(show, use_container_width=True, hide_index=True)
with right:
    st.subheader("🗓️ Recent Games")
    recent_tbl = log.tail(10).iloc[::-1].copy()
    recent_tbl["Loc"] = np.where(recent_tbl["home"], "H", "A")
    recent_tbl["TOI"] = recent_tbl["toi"].map(lambda x: "n/a" if np.isnan(x) else f"{x:.1f}")
    st.dataframe(
        recent_tbl[["date", "opp", "Loc", "shots", "TOI"]].rename(columns={"date": "Date", "opp": "Opp", "shots": "SOG"}),
        use_container_width=True, hide_index=True,
    )
