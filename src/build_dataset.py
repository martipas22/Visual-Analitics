"""Raw Transfermarkt CSVs -> one row per player and season (top 5 leagues).

Match stats come from the league games of each season. The target is the last market
value published between January and June, when the season's stats are already known.

    python src/build_dataset.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def read(name, **kw):
    path = C.RAW_DIR / f"{name}.csv"
    if not path.exists():
        sys.exit(f"Missing {path}. Run  python src/download_data.py  first.")
    return pd.read_csv(path, low_memory=False, **kw)


def load_raw():
    players = read("players", parse_dates=["date_of_birth"])
    valuations = read("player_valuations", usecols=["player_id", "date", "market_value_in_eur"],
                      parse_dates=["date"])
    appearances = read("appearances", usecols=["game_id", "player_id", "player_club_id", "competition_id",
                                               "yellow_cards", "red_cards", "goals", "assists",
                                               "minutes_played"])
    games = read("games", usecols=["game_id", "competition_id", "season", "home_club_id", "away_club_id"])
    clubs = read("clubs", usecols=["club_id", "name"])
    return players, valuations, appearances, games, clubs


def season_stats(appearances, games, clubs):
    """League stats per player and season. The league is taken from the games themselves,
    so a relegated club does not count as a top-5 club in the seasons it played lower down."""
    league_games = games[games["competition_id"].isin(C.TOP5_LEAGUES) & (games["season"] >= C.FIRST_SEASON)]
    app = appearances.merge(league_games[["game_id", "season"]], on="game_id", how="inner")

    # A player who changed club mid-season is assigned to the club where he played more minutes
    club_minutes = (app.groupby(["player_id", "season", "player_club_id", "competition_id"])["minutes_played"]
                    .sum().reset_index()
                    .sort_values("minutes_played", ascending=False)
                    .drop_duplicates(["player_id", "season"])
                    .rename(columns={"player_club_id": "club_id", "competition_id": "league_code"})
                    .drop(columns="minutes_played"))

    stats = (app.groupby(["player_id", "season"])
             .agg(games=("game_id", "nunique"),
                  minutes=("minutes_played", "sum"),
                  goals=("goals", "sum"),
                  assists=("assists", "sum"),
                  yellow_cards=("yellow_cards", "sum"),
                  red_cards=("red_cards", "sum"))
             .reset_index()
             .merge(club_minutes, on=["player_id", "season"], how="left"))

    # 1.0 = he played every minute of every league game of his club
    club_games = (pd.concat([league_games[["season", "home_club_id"]].rename(columns={"home_club_id": "club_id"}),
                             league_games[["season", "away_club_id"]].rename(columns={"away_club_id": "club_id"})])
                  .value_counts().rename("club_games").reset_index())
    stats = stats.merge(club_games, on=["club_id", "season"], how="left")
    stats["minutes_share"] = (stats["minutes"] / (stats["club_games"] * 90)).clip(upper=1)

    per90 = stats["minutes"].replace(0, np.nan) / 90
    stats["goals_per90"] = (stats["goals"] / per90).fillna(0)
    stats["assists_per90"] = (stats["assists"] / per90).fillna(0)

    stats = stats.merge(clubs.rename(columns={"name": "club_name"}), on="club_id", how="left")
    return stats.drop(columns="club_games")


def season_values(valuations):
    """Value at the end of each season (target) and at its start (used for club strength)."""
    v = valuations.dropna().sort_values("date")
    # Jan-Jun belongs to the season that started the previous summer
    v["season"] = np.where(v["date"].dt.month >= 7, v["date"].dt.year, v["date"].dt.year - 1)
    target = (v[v["date"].dt.month <= 6].groupby(["player_id", "season"])["market_value_in_eur"].last()
              .rename("market_value_eur").reset_index())

    # Last value before 1 July, so it only uses information from before the season
    v["season_next"] = v["season"] + 1
    prev = (v.groupby(["player_id", "season_next"])["market_value_in_eur"].last()
            .rename("prev_value_eur").reset_index().rename(columns={"season_next": "season"}))
    return target.merge(prev, on=["player_id", "season"], how="left")


def build():
    players, valuations, appearances, games, clubs = load_raw()
    stats = season_stats(appearances, games, clubs)
    values = season_values(valuations)

    df = stats.merge(values, on=["player_id", "season"], how="inner")
    keep = ["player_id", "name", "date_of_birth", "position", "sub_position", "foot",
            "height_in_cm", "country_of_citizenship"]
    df = df.merge(players[keep], on="player_id", how="left")

    df = df[df["minutes"] >= C.MIN_MINUTES]
    df = df[df["position"].notna() & (df["position"] != "Missing")]

    season_end = pd.to_datetime((df["season"] + 1).astype(str) + "-06-30")
    df["age"] = ((season_end - df["date_of_birth"]).dt.days / 365.25).round(1)
    df["league"] = df["league_code"].map(C.TOP5_LEAGUES)
    df["market_value_m"] = df["market_value_eur"] / 1e6
    df["prev_value_m"] = df["prev_value_eur"] / 1e6

    # Club strength: average value of his teammates before the season. The player himself
    # is left out, otherwise his own previous value would leak into the feature.
    grp = df.groupby(["club_id", "season"])["prev_value_m"]
    total, count = grp.transform("sum"), grp.transform("count")
    own = df["prev_value_m"].notna()
    df["club_prev_mean_value_m"] = ((total - df["prev_value_m"].fillna(0))
                                    / (count - own).replace(0, np.nan))

    df["season_label"] = df["season"].astype(str) + "/" + (df["season"] + 1).astype(str).str[-2:]
    df = df.drop(columns=["date_of_birth", "market_value_eur", "prev_value_eur"])
    df = df.dropna(subset=["age", C.TARGET]).reset_index(drop=True)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.DATASET_CSV, index=False)
    per_season = df.groupby("season").size()
    clubs_per_league = df.groupby(["season", "league"])["club_id"].nunique()
    print(f"Saved {len(df):,} player-seasons, {df['player_id'].nunique():,} players, "
          f"seasons {df['season'].min()}-{df['season'].max()} ({per_season.min()}-{per_season.max()} per season), "
          f"clubs per league and season: {clubs_per_league.min()}-{clubs_per_league.max()} -> {C.DATASET_CSV}")
    return df


if __name__ == "__main__":
    build()
