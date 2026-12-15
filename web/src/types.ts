// Shape of GET /api/board (written by willheplay/live.py).
/** Game statuses, then the practice statuses shown before a club's game statuses are out (and in the trail). */
export type Status = "Questionable" | "Doubtful" | "Out" | "Cleared" | "DNP" | "LP" | "FP" | "Listed"

export interface Player {
  /** NFL (gsis) id, or "name:<name>" when the player could not be identified */
  person_id: string
  name: string
  position: string
  /** QB RB WR TE OL DL LB DB, ST (kickers, punters, long snappers) or other */
  pos_group: string
  headshot: string | null
  status: Status
  /** practice days so far, then each game status seen, e.g. DNP → LP → FP → Questionable */
  path: Status[]
  /** given no game status once statuses are out (expected to play) */
  upgraded: boolean
  /** ruled Out */
  downgraded?: boolean
  /** on the practice report, game status not out yet (the chance is from his practice days so far) */
  pending?: boolean
  /** which models scored him: after the first or second practice report, or once game statuses are out */
  stage?: "day1" | "day2" | "final" | null
  reason: string | null
  practice: Record<string, string>
  p_play: number | null
  why: string | null
  result: "played" | "dnp" | null
  snaps: number | null
  /** chance and explanation from every fitted model, keyed by model name */
  models?: Record<string, { p_play: number | null; why: string | null }> | null
}

export interface ModelInfo {
  name: string; label: string; log_loss: number | null; auc: number | null
  /** held-out accuracy at each point in the week */
  stages?: Record<string, { log_loss?: number; auc?: number }>
}

export interface Team {
  side: "away" | "home"
  code: string
  name: string
  logo: string
  score: number | null
  players: Player[]
}

export interface Game {
  game_id: string
  tip_utc: string | null
  tip_et: string
  state: "scheduled" | "live" | "final"
  status_text: string
  teams: [Team, Team]
}

export interface Board {
  season?: number; week?: number; label?: string; first_day?: string; last_day?: string
  default_model?: string; models?: ModelInfo[]; latest_report_et?: string; updated_et?: string; games: Game[]
}

export interface BoardResponse {
  today: string
  board: Board
  status: { running?: boolean; ok?: boolean; finished?: string; error?: string }
}
