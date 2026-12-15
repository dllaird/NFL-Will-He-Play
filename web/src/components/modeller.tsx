// The Modeller tab: pick any player on a club playing this week, set his practice days and game status, and read
// the chance he plays. The chances are worked out ahead of time for every combination (willheplay/modeller.py) and
// looked up here; key() must match modeller.key there.
import { useEffect, useMemo, useState } from "react"
import { RotateCcw, Search } from "lucide-react"
import { cn } from "@/lib/utils"
import { Input } from "@/components/ui/input"
import { Headshot, TONE_TEXT, pct, tone } from "@/components/board"

interface MTeam {
  name: string; opponent: string; home: boolean; logo: string; kickoff_et: string
  /** the club's practice days this week, e.g. ["Mon", "Tue", "Wed"] */
  days: string[]
  reported: number; final: boolean
}
interface MPlayer {
  id: string; name: string; team: string; position: string; pos_group: string; headshot: string | null
  /** his actual practice days (D L F N, - not reported yet) and game status (- Q D O C) */
  days: string; status: string; on_report: boolean
}
interface MIndex {
  keys: string[]; out_rate: number; updated_et?: string
  teams: Record<string, MTeam>; players: MPlayer[]
  models: { name: string; label: string }[]; default_model: string | null
}
/** gsis_id -> model -> chance per key, per mille */
type MChances = Record<string, Record<string, number[]>>

/** The combination the models tell apart (see willheplay/modeller.py). */
export function key(days: string, status: string): string {
  if (status === "O") return "O"
  const t = days.replace(/-+$/, "").replace(/-/g, "N")
  if (status === "Q" || status === "D") return t.length === 3 ? `${t}|${status}` : `_${t ? t[t.length - 1] : "N"}|${status}`
  if (status === "C") return `${t.padEnd(3, "N")}|C`
  return /[^N]/.test(t) ? `${t}|-` : "|-"
}

/** Which model the chance comes from, in words. */
function basis(k: string): string {
  if (k === "O") return "Players ruled Out: how often they have played."
  const [days, st] = k.split("|")
  if (st === "Q" || st === "D")
    return days.length === 3 ? "Model for game statuses, with all three practice days."
      : "Model for game statuses, with the last practice day entered (fill in all three days to use the whole week)."
  if (st === "C") return "Model for players given no game status (practice days left blank count as not listed)."
  if (!days) return "Nothing entered: scored as a player given no game status who was on no practice report."
  return `Model after ${["the first", "the second", "all three"][days.length - 1]} practice report${days.length > 1 ? "s" : ""}, before game statuses are out.`
}

const DAY_OPTS: [string, string][] = [["-", "—"], ["D", "DNP"], ["L", "LP"], ["F", "FP"], ["N", "Not listed"]]
const STATUS_OPTS: [string, string][] = [["-", "Not out yet"], ["Q", "Questionable"], ["D", "Doubtful"], ["O", "Out"], ["C", "No status"]]
const DAY_WORDS: Record<string, string> = { D: "DNP", L: "LP", F: "FP", N: "not listed", "-": "—" }
const STATUS_WORDS: Record<string, string> = { "-": "game status not out yet", Q: "Questionable", D: "Doubtful", O: "Out", C: "no game status" }
const MODEL_NAMES: Record<string, string> = { lightgbm: "LightGBM", spline: "Spline", status: "Status only" }

function Segmented({ label, options, value, onChange }: {
  label: string; options: [string, string][]; value: string; onChange: (v: string) => void
}) {
  return (
    <div className="flex flex-wrap items-center gap-1.5" role="radiogroup" aria-label={label}>
      <span className="w-24 shrink-0 text-xs text-muted-foreground">{label}</span>
      {options.map(([v, text]) => (
        <button key={v} type="button" role="radio" aria-checked={value === v} onClick={() => onChange(v)}
          className={cn("h-8 rounded-md border px-2.5 font-mono text-xs outline-none focus-visible:border-ring",
            value === v ? "border-accent bg-accent/15 text-foreground" : "border-border bg-card text-muted-foreground hover:text-foreground")}>
          {text}
        </button>
      ))}
    </div>
  )
}

export function Modeller({ base, version, model }: { base: string; version?: string; model: string }) {
  const [index, setIndex] = useState<MIndex | null>(null)
  const [failed, setFailed] = useState(false)
  const [chances, setChances] = useState<Record<string, MChances>>({})
  const [query, setQuery] = useState("")
  const [picked, setPicked] = useState<string | null>(() => {
    const p = new URLSearchParams(location.search).get("player")
    if (p) return p
    try { return localStorage.getItem("modeller-player") } catch { return null }
  })
  const [days, setDays] = useState("---")
  const [status, setStatus] = useState("-")
  const bust = version ? `?t=${encodeURIComponent(version)}` : ""

  useEffect(() => {
    fetch(`${base}index.json${bust}`, { cache: "no-store" }).then(r => { if (!r.ok) throw new Error(); return r.json() })
      .then((d: MIndex) => { setIndex(d); setChances({}); setFailed(false) }).catch(() => setFailed(true))
  }, [base, bust])

  const player = index?.players.find(p => p.id === picked) ?? null
  const team = player ? index?.teams[player.team] : undefined

  // load his club's chances
  useEffect(() => {
    if (!player || chances[player.team]) return
    fetch(`${base}${player.team}.json${bust}`, { cache: "no-store" }).then(r => r.json())
      .then((d: MChances) => setChances(c => ({ ...c, [player.team]: d }))).catch(() => {})
  }, [player, chances, base, bust])

  // start from his actual values
  const reset = () => { if (player) { setDays(player.days); setStatus(player.status) } }
  useEffect(reset, [player?.id])   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { try { if (picked) localStorage.setItem("modeller-player", picked) } catch { /* private mode */ } }, [picked])

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!index || !q) return []
    return index.players.filter(p => p.name.toLowerCase().includes(q) || p.team.toLowerCase() === q
      || (index.teams[p.team]?.name ?? "").toLowerCase().includes(q))
      .sort((a, b) => Number(b.on_report) - Number(a.on_report)).slice(0, 12)
  }, [index, query])

  if (failed) return <p className="rounded-lg border border-dashed border-border px-4 py-10 text-center text-muted-foreground">The Modeller isn't available until the next update.</p>
  if (!index) return <p className="px-1 text-muted-foreground">Loading players…</p>

  const k = key(days, status)
  const j = index.keys.indexOf(k)
  const row = player ? chances[player.team]?.[player.id] : undefined
  const names = index.models.map(m => m.name)
  const chosen = names.includes(model) ? model : index.default_model ?? names[0]
  const at = (n: string) => row && j >= 0 && row[n] ? row[n][j] / 1000 : null
  const actual = player ? `${player.days.split("").filter(c => c !== "-").map(c => DAY_WORDS[c]).join(" → ") || "no practice reports yet"}; ${STATUS_WORDS[player.status]}` : ""
  const edited = player && (days !== player.days || status !== player.status)

  return (
    <div className="space-y-6">
      {/* search */}
      <div className="relative max-w-md">
        <label className="flex items-center gap-2 rounded-lg border border-border bg-card px-3 focus-within:border-ring">
          <Search className="size-4 shrink-0 text-muted-foreground" aria-hidden />
          <Input type="search" value={query} onChange={e => setQuery(e.target.value)} placeholder={`Search ${index.players.length.toLocaleString()} players`}
            aria-label="Search players"
            className="h-10 border-0 bg-transparent px-1 font-mono text-[13px] shadow-none placeholder:text-muted-foreground/60 focus-visible:ring-0 dark:bg-transparent" />
        </label>
        {matches.length > 0 && (
          <ul className="absolute z-10 mt-1 w-full overflow-hidden rounded-lg border border-border bg-popover shadow-lg" role="listbox">
            {matches.map(p => (
              <li key={p.id}>
                <button type="button" onClick={() => { setPicked(p.id); setQuery("") }}
                  className="flex w-full items-center gap-3 px-3 py-2 text-left text-sm hover:bg-muted focus-visible:bg-muted outline-none">
                  <Headshot url={p.headshot} className="size-7" />
                  <span className="font-semibold text-foreground">{p.name}</span>
                  <span className="text-xs text-muted-foreground">{p.position} · {p.team}</span>
                  {p.on_report && <span className="ml-auto text-[11px] text-p-mid">on report</span>}
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>

      {!player ? (
        <p className="rounded-lg border border-dashed border-border px-4 py-10 text-center text-muted-foreground">
          Search for a player on any club playing this week, then set his practice days and game status.
        </p>
      ) : (
        <section className="grid gap-6 rounded-lg border border-border bg-card p-5 md:grid-cols-[1fr_16rem]">
          <div className="space-y-5">
            <div className="flex items-center gap-3">
              <Headshot url={player.headshot} className="size-12" />
              <div className="min-w-0">
                <div className="text-lg font-semibold text-foreground">{player.name}</div>
                <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  {team && <img src={team.logo} alt="" className="size-4" />}
                  {player.position} · {team?.name ?? player.team} · {team?.home ? "vs" : "@"} {team?.opponent} {team?.kickoff_et}
                </div>
              </div>
            </div>
            <div className="text-xs text-muted-foreground">Actual this week: <span className="text-foreground">{actual}</span></div>

            <div className="space-y-2">
              {[0, 1, 2].map(i => (
                <Segmented key={i} label={`${team?.days[i] ?? `Day ${i + 1}`} practice`} options={DAY_OPTS} value={days[i]}
                  onChange={v => setDays(d => d.slice(0, i) + v + d.slice(i + 1))} />
              ))}
              <Segmented label="Game status" options={STATUS_OPTS} value={status} onChange={setStatus} />
            </div>
            <button type="button" onClick={reset} disabled={!edited}
              className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs text-muted-foreground hover:text-foreground disabled:opacity-40">
              <RotateCcw className="size-3.5" aria-hidden /> Reset to actual
            </button>
          </div>

          <div className="space-y-4 md:border-l md:border-border md:pl-6">
            <div>
              <div className="text-xs text-muted-foreground">Chance he plays · {MODEL_NAMES[chosen ?? ""] ?? chosen}</div>
              <div className={cn("mt-1 text-5xl font-bold tabular-nums", TONE_TEXT[tone(at(chosen ?? ""))])}>
                {row ? pct(at(chosen ?? "")) || "—" : "…"}
              </div>
            </div>
            <ul className="space-y-1 text-sm">
              {names.filter(n => n !== chosen).map(n => (
                <li key={n} className="flex justify-between gap-3">
                  <span className="text-muted-foreground">{MODEL_NAMES[n] ?? n}</span>
                  <span className={cn("tabular-nums font-semibold", TONE_TEXT[tone(at(n))])}>{row ? pct(at(n)) : "…"}</span>
                </li>
              ))}
            </ul>
            <p className="text-xs leading-relaxed text-muted-foreground">{basis(k)}</p>
            {!player.on_report && <p className="text-xs leading-relaxed text-muted-foreground">Not on this week's report, so no injury is known: he is scored with an unspecified one.</p>}
          </div>
        </section>
      )}
    </div>
  )
}
