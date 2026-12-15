"""The 32 clubs: nflverse code -> official site domain, nickname, and ESPN code (logos and live scores)."""

CLUBS = {
    "ARI": ("azcardinals.com", "Cardinals"), "ATL": ("atlantafalcons.com", "Falcons"),
    "BAL": ("baltimoreravens.com", "Ravens"), "BUF": ("buffalobills.com", "Bills"),
    "CAR": ("panthers.com", "Panthers"), "CHI": ("chicagobears.com", "Bears"), "CIN": ("bengals.com", "Bengals"),
    "CLE": ("clevelandbrowns.com", "Browns"), "DAL": ("dallascowboys.com", "Cowboys"),
    "DEN": ("denverbroncos.com", "Broncos"), "DET": ("detroitlions.com", "Lions"), "GB": ("packers.com", "Packers"),
    "HOU": ("houstontexans.com", "Texans"), "IND": ("colts.com", "Colts"), "JAX": ("jaguars.com", "Jaguars"),
    "KC": ("chiefs.com", "Chiefs"), "LV": ("raiders.com", "Raiders"), "LAC": ("chargers.com", "Chargers"),
    "LA": ("therams.com", "Rams"), "MIA": ("miamidolphins.com", "Dolphins"), "MIN": ("vikings.com", "Vikings"),
    "NE": ("patriots.com", "Patriots"), "NO": ("neworleanssaints.com", "Saints"), "NYG": ("giants.com", "Giants"),
    "NYJ": ("newyorkjets.com", "Jets"), "PHI": ("philadelphiaeagles.com", "Eagles"),
    "PIT": ("steelers.com", "Steelers"), "SF": ("49ers.com", "49ers"), "SEA": ("seahawks.com", "Seahawks"),
    "TB": ("buccaneers.com", "Buccaneers"), "TEN": ("tennesseetitans.com", "Titans"),
    "WAS": ("commanders.com", "Commanders"),
}
NICK = {v[1].lower(): k for k, v in CLUBS.items()}
NICK.update({"redskins": "WAS", "team": "WAS"})
ESPN = {"LA": "LAR", "WAS": "WSH"}                      # where ESPN's code differs
FROM_ESPN = {v: k for k, v in ESPN.items()}
