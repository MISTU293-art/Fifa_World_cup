import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("World.csv")

df = df.dropna(subset=[
    "Home Team Name",
    "Away Team Name",
    "Home Team Goals",
    "Away Team Goals"
])

df["Home Team Goals"] = df["Home Team Goals"].astype(int)
df["Away Team Goals"] = df["Away Team Goals"].astype(int)

# =====================================================
# DATASET INFORMATION
# =====================================================

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

if "Year" in df.columns:
    print("Start Year :", df["Year"].min())
    print("End Year   :", df["Year"].max())

elif "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"])
    print("First Match :", df["Date"].min())
    print("Last Match  :", df["Date"].max())

print("Total Matches :", len(df))

# =====================================================
# TEAM STATISTICS
# =====================================================

team_stats = {}

def create_team(team):
    if team not in team_stats:
        team_stats[team] = {
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "goals_for": 0,
            "goals_against": 0
        }

rows = []

# =====================================================
# FEATURE CREATION
# =====================================================

for _, match in df.iterrows():

    home = match["Home Team Name"]
    away = match["Away Team Name"]

    hg = match["Home Team Goals"]
    ag = match["Away Team Goals"]

    create_team(home)
    create_team(away)

    home_stats = team_stats[home]
    away_stats = team_stats[away]

    # Historical features BEFORE current match

    home_games = max(home_stats["games"], 1)
    away_games = max(away_stats["games"], 1)

    home_win_rate = home_stats["wins"] / home_games
    away_win_rate = away_stats["wins"] / away_games

    home_draw_rate = home_stats["draws"] / home_games
    away_draw_rate = away_stats["draws"] / away_games

    home_goal_diff = (
        home_stats["goals_for"] -
        home_stats["goals_against"]
    ) / home_games

    away_goal_diff = (
        away_stats["goals_for"] -
        away_stats["goals_against"]
    ) / away_games

    # Target

    if hg > ag:
        result = 1       # Home Win
    elif hg < ag:
        result = -1      # Away Win
    else:
        result = 0       # Draw

    rows.append({
        "home_win_rate": home_win_rate,
        "away_win_rate": away_win_rate,
        "home_draw_rate": home_draw_rate,
        "away_draw_rate": away_draw_rate,
        "home_goal_diff": home_goal_diff,
        "away_goal_diff": away_goal_diff,
        "win_rate_diff": home_win_rate - away_win_rate,
        "goal_diff_gap": home_goal_diff - away_goal_diff,
        "result": result
    })

    # Update statistics

    home_stats["games"] += 1
    away_stats["games"] += 1

    home_stats["goals_for"] += hg
    home_stats["goals_against"] += ag

    away_stats["goals_for"] += ag
    away_stats["goals_against"] += hg

    if hg > ag:
        home_stats["wins"] += 1
        away_stats["losses"] += 1

    elif hg < ag:
        away_stats["wins"] += 1
        home_stats["losses"] += 1

    else:
        home_stats["draws"] += 1
        away_stats["draws"] += 1

# =====================================================
# MACHINE LEARNING DATA
# =====================================================

feature_df = pd.DataFrame(rows)

X = feature_df.drop("result", axis=1)
y = feature_df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================================
# MODEL TRAINING
# =====================================================

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report\n")
print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Away Win",
            "Draw",
            "Home Win"
        ]
    )
)

# =====================================================
# TEAM RANKING
# =====================================================

ranking = []

for team, stats in team_stats.items():

    if stats["games"] < 5:
        continue

    win_rate = stats["wins"] / stats["games"]

    draw_rate = stats["draws"] / stats["games"]

    goal_diff = (
        stats["goals_for"] -
        stats["goals_against"]
    )

    avg_goals = (
        stats["goals_for"] /
        stats["games"]
    )

    score = (
        win_rate * 0.60 +
        draw_rate * 0.10 +
        (goal_diff / stats["games"]) * 0.30
    )

    ranking.append({
        "Team": team,
        "Games": stats["games"],
        "Wins": stats["wins"],
        "Draws": stats["draws"],
        "Losses": stats["losses"],
        "Goals For": stats["goals_for"],
        "Goals Against": stats["goals_against"],
        "Goal Diff": goal_diff,
        "Win Rate": round(win_rate * 100, 2),
        "Average Goals": round(avg_goals, 2),
        "Score": round(score, 4)
    })

ranking = sorted(
    ranking,
    key=lambda x: x["Score"],
    reverse=True
)

# =====================================================
# BEST TEAM
# =====================================================

best_team = ranking[0]

print("\n" + "=" * 60)
print("BEST TEAM IN DATASET")
print("=" * 60)

for key, value in best_team.items():
    print(f"{key:<15}: {value}")

# =====================================================
# TOP 20 TEAMS
# =====================================================

print("\n" + "=" * 60)
print("TOP 20 TEAMS")
print("=" * 60)

for rank, team in enumerate(ranking[:20], start=1):

    print(
        f"{rank:2}. "
        f"{team['Team']:<25} "
        f"W:{team['Wins']:3} "
        f"D:{team['Draws']:3} "
        f"L:{team['Losses']:3} "
        f"Win%:{team['Win Rate']:6.2f} "
        f"GD:{team['Goal Diff']:5}"
    )

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

print(importance.to_string(index=False))