"""Build the player-season dataset from the raw Transfermarkt CSV files.

One row = one player in one season of the top 5 leagues.
Target = the player's last market value published in the second half of that season
(January to June), so the stats of the season are already known when the value is set.

Usage:
    python src/build_dataset.py
"""
import sys

import numpy as np
import pandas as pd

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C  # noqa: E402


def read(name, **kw):
    path = C.RAW_DIR / f"{name}.csv"
    if not path.exists():
        sys.exit(f"Missing {path}. Download the Kaggle dataset first (see data/raw/README.md).")
    return pd.read_csv(path, low_memory=False, **kw)


def load_raw():
    players = read("players")
    valuations = read("player_valuations")
    appearances = read("appearances")
    games = read("games", usecols=["game_id", "season"])
    clubs = read("clubs", usecols=["club_id", "name", "domestic_competition_id"])
    for df in (players, valuations, appearances):
        for col in ("date", "date_of_birth"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return players, valuations, appearances, games, clubs


def season_stats(appearances, games, clubs):
    """Aggregate match stats per player and season (all competitions)."""
    app = appearances.merge(games, on="game_id", how="left")
    app = app[app["season"] >= C.FIRST_SEASON]

    # Club where the player played most minutes that season -> his league
    club_minutes = (app.groupby(["player_id", "season", "player_club_id"])["minutes_played"]
                    .sum().reset_index()
                    .sort_values("minutes_played", ascending=False)
                    .drop_duplicates(["player_id", "season"]))
    club_minutes = club_minutes.rename(columns={"player_club_id": "club_id"})[["player_id", "season", "club_id"]]

    stats = (app.groupby(["player_id", "season"])
             .agg(games=("game_id", "nunique"),
                  minutes=("minutes_played", "sum"),
                  goals=("goals", "sum"),
                  assists=("assists", "sum"),
                  yellow_cards=("yellow_cards", "sum"),
                  red_cards=("red_cards", "sum"))
             .reset_index())
    stats = stats.merge(club_minutes, on=["player_id", "season"], how="left")

    # Share of the club's available minutes that the player actually played
    club_games = app.groupby(["player_club_id", "season"])["game_id"].nunique().rename("club_games").reset_index()
    club_games = club_games.rename(columns={"player_club_id": "club_id"})
    stats = stats.merge(club_games, on=["club_id", "season"], how="left")
    stats["minutes_share"] = (stats["minutes"] / (stats["club_games"] * 90)).clip(upper=1)

    per90 = stats["minutes"].replace(0, np.nan) / 90
    stats["goals_per90"] = (stats["goals"] / per90).fillna(0)
    stats["assists_per90"] = (stats["assists"] / per90).fillna(0)

    stats = stats.merge(clubs.rename(columns={"name": "club_name", "domestic_competition_id": "league_code"}),
                        on="club_id", how="left")
    return stats.drop(columns="club_games")


def season_values(valuations):
    """Target value (end of season) and previous value (start of season) per player-season."""
    v = valuations[["player_id", "date", "market_value_in_eur"]].dropna().sort_values("date")
    # A date in Jan-Jun belongs to the season that started the previous summer
    v["season"] = np.where(v["date"].dt.month >= 7, v["date"].dt.year, v["date"].dt.year - 1)
    second_half = v[v["date"].dt.month <= 6]
    target = (second_half.groupby(["player_id", "season"])["market_value_in_eur"].last()
              .rename("market_value_eur").reset_index())

    # Last value known before the season started (1 July): only past information
    v["season_next"] = np.where(v["date"].dt.month >= 7, v["date"].dt.year + 1, v["date"].dt.year)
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
    df = df.merge(players[[c for c in keep if c in players.columns]], on="player_id", how="left")

    df = df[df["league_code"].isin(C.TOP5_LEAGUES)]
    df = df[df["minutes"] >= C.MIN_MINUTES]
    df = df[df["position"].notna() & (df["position"] != "Missing")]

    season_end = pd.to_datetime(df["season"].astype(int).astype(str) + "-06-30") + pd.DateOffset(years=1)
    df["age"] = ((season_end - df["date_of_birth"]).dt.days / 365.25).round(1)
    df["league"] = df["league_code"].map(C.TOP5_LEAGUES)
    df["market_value_m"] = df["market_value_eur"] / 1e6
    df["prev_value_m"] = df["prev_value_eur"] / 1e6

    # Club strength = average value of the squad before the season started (past info only)
    club_prev = df.groupby(["club_id", "season"])["prev_value_m"].mean().rename("club_prev_mean_value_m")
    df = df.merge(club_prev.reset_index(), on=["club_id", "season"], how="left")

    df["season_label"] = df["season"].astype(int).astype(str) + "/" + (df["season"].astype(int) + 1).astype(str).str[-2:]
    df = df.drop(columns=["date_of_birth", "market_value_eur", "prev_value_eur"])
    df = df.dropna(subset=["age", C.TARGET]).reset_index(drop=True)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.DATASET_CSV, index=False)
    print(f"Saved {len(df):,} player-seasons, {df['player_id'].nunique():,} players, "
          f"seasons {df['season'].min()}-{df['season'].max()} -> {C.DATASET_CSV}")
    return df


if __name__ == "__main__":
    build()
