import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { Badge } from "@/components/ui/badge"
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"

interface AnalyticsPanelProps {
  stats?: Record<string, number | string>
  events?: Array<{ frame: number; type: string; label: string }>
  confidence?: number
}

// ── Default hardcoded data ────────────────────────────────────────────

const DEFAULT_STATS = {
  maxSpeed: 312,
  avgSpeed: 187,
  distance: "4,521",
  visibility: 94.2,
  accelEvents: 12,
  framesTracked: 940,
}

const DEFAULT_EVENTS: Array<{
  frame: number
  type: "locked" | "lost" | "recovery" | "sprint" | "complete" | "shooting"
  label: string
}> = [
  { frame: 0, type: "locked", label: "Target Locked" },
  { frame: 234, type: "sprint", label: "Sprint Detected" },
  { frame: 456, type: "lost", label: "Target Lost" },
  { frame: 461, type: "recovery", label: "ReID Recovery" },
  { frame: 612, type: "shooting", label: "Shooting Form" },
  { frame: 780, type: "lost", label: "Target Lost" },
  { frame: 785, type: "recovery", label: "ReID Recovery" },
  { frame: 940, type: "complete", label: "Processing Complete" },
]

const EVENT_DOT_COLORS: Record<string, string> = {
  locked: "bg-emerald-500",
  lost: "bg-red-500",
  recovery: "bg-blue-500",
  sprint: "bg-amber-500",
  shooting: "bg-amber-500",
  complete: "bg-emerald-500",
}

const STANCE_DATA = [
  { label: "Standing", pct: 45, color: "bg-gray-400" },
  { label: "Running", pct: 35, color: "bg-blue-500" },
  { label: "Jumping", pct: 12, color: "bg-amber-500" },
  { label: "Crouching", pct: 8, color: "bg-emerald-500" },
]

const CONFIDENCE_COMPONENTS = [
  { label: "Detection", score: 0.92 },
  { label: "Tracker", score: 0.78 },
  { label: "OCR", score: 1.0 },
  { label: "ReID", score: 0.65 },
]

const LOG_LINES = [
  "🎯 [TargetLocker] Locked target #23 (IoU=0.87)",
  "🔢 [JerseyOCR] Tracker #23 → jersey #7",
  "🦴 [PoseEstimator] Matched pose #0 (IoU=0.92)",
  "📊 [Confidence] Score: 0.84 (det=0.92, trk=0.78, ocr=1.00, reid=0.65)",
  "🏃 [MotionAnalyzer] Sprint detected — speed=312 px/s",
  "⚠️ [TargetLocker] Target lost at frame 456",
  "🔄 [ReID] Recovery successful — matched #23 (sim=0.91)",
  "🎯 [TargetLocker] Re-locked target #23 (IoU=0.89)",
  "🏀 [PoseEstimator] Shooting form detected — elbow angle=94°",
  "⚠️ [TargetLocker] Target lost at frame 780",
  "🔄 [ReID] Recovery successful — matched #23 (sim=0.88)",
  "✅ [Pipeline] Processing complete — 940/1000 frames tracked",
]

// ── Sub-components ────────────────────────────────────────────────────

function StatBlock({
  label,
  value,
  unit,
  colorClass,
}: {
  label: string
  value: string | number
  unit?: string
  colorClass: string
}) {
  return (
    <div className="bg-muted rounded-md p-5">
      <p className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
        {label}
      </p>
      <p className="mt-2">
        <span className={`text-3xl font-extrabold ${colorClass}`}>{value}</span>
        {unit && (
          <span className="ml-1.5 text-base font-semibold text-muted-foreground">
            {unit}
          </span>
        )}
      </p>
    </div>
  )
}

function StatsTab() {
  return (
    <div className="grid grid-cols-2 gap-4">
      <StatBlock
        label="Max Speed"
        value={DEFAULT_STATS.maxSpeed}
        unit="px/s"
        colorClass="text-blue-500"
      />
      <StatBlock
        label="Avg Speed"
        value={DEFAULT_STATS.avgSpeed}
        unit="px/s"
        colorClass="text-emerald-500"
      />
      <StatBlock
        label="Distance"
        value={DEFAULT_STATS.distance}
        unit="px"
        colorClass="text-amber-500"
      />
      <StatBlock
        label="Visibility"
        value={DEFAULT_STATS.visibility}
        unit="%"
        colorClass="text-blue-500"
      />
      <StatBlock
        label="Accel Events"
        value={DEFAULT_STATS.accelEvents}
        colorClass="text-red-500"
      />
      <StatBlock
        label="Frames Tracked"
        value={DEFAULT_STATS.framesTracked}
        unit="/ 1000"
        colorClass="text-emerald-500"
      />
    </div>
  )
}

function TimelineTab() {
  return (
    <div className="flex flex-col gap-1">
      {DEFAULT_EVENTS.map((evt, i) => (
        <div
          key={i}
          className="flex items-center gap-3 rounded-md px-4 py-3 transition-colors hover:bg-muted"
        >
          <span
            className={`h-3 w-3 shrink-0 rounded-full ${EVENT_DOT_COLORS[evt.type] ?? "bg-gray-400"}`}
          />
          <span className="flex-1 text-sm font-medium text-foreground">
            {evt.label}
          </span>
          <span className="text-xs font-bold tracking-wider text-muted-foreground">
            F{evt.frame}
          </span>
        </div>
      ))}
    </div>
  )
}

function PoseTab() {
  return (
    <div className="space-y-6">
      {/* Stance Distribution */}
      <div>
        <h4 className="mb-4 text-sm font-bold uppercase tracking-wider text-muted-foreground">
          Stance Distribution
        </h4>
        <div className="space-y-3">
          {STANCE_DATA.map((s) => (
            <div key={s.label} className="flex items-center gap-3">
              <span className="w-20 text-sm font-medium text-foreground">
                {s.label}
              </span>
              <div className="relative h-6 flex-1 overflow-hidden rounded-md bg-muted">
                <div
                  className={`absolute inset-y-0 left-0 rounded-md ${s.color}`}
                  style={{ width: `${s.pct}%` }}
                />
              </div>
              <span className="w-10 text-right text-sm font-bold text-foreground">
                {s.pct}%
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Extra stats */}
      <div className="grid grid-cols-2 gap-4">
        <div className="rounded-md bg-muted p-5">
          <p className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
            Arm Angle (avg)
          </p>
          <p className="mt-2 text-3xl font-extrabold text-foreground">
            94<span className="ml-1 text-base font-semibold text-muted-foreground">°</span>
          </p>
        </div>
        <div className="rounded-md bg-muted p-5">
          <p className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
            Shooting Form Events
          </p>
          <p className="mt-2 text-3xl font-extrabold text-amber-500">3</p>
        </div>
      </div>
    </div>
  )
}

function ConfidenceTab({ confidence = 0.84 }: { confidence?: number }) {
  const borderColor =
    confidence > 0.7
      ? "border-emerald-500"
      : confidence >= 0.4
        ? "border-amber-500"
        : "border-red-500"

  return (
    <div className="flex flex-col items-center gap-8">
      {/* Large circle indicator */}
      <div
        className={`flex h-40 w-40 items-center justify-center rounded-full border-8 ${borderColor}`}
      >
        <span className="text-4xl font-extrabold text-foreground">
          {confidence.toFixed(2)}
        </span>
      </div>

      {/* Component scores */}
      <div className="w-full space-y-3">
        <h4 className="text-sm font-bold uppercase tracking-wider text-muted-foreground">
          Component Scores
        </h4>
        {CONFIDENCE_COMPONENTS.map((c) => (
          <div key={c.label} className="flex items-center gap-3">
            <span className="w-20 text-sm font-medium text-foreground">
              {c.label}
            </span>
            <div className="relative h-5 flex-1 overflow-hidden rounded-md bg-muted">
              <div
                className="absolute inset-y-0 left-0 rounded-md bg-blue-500"
                style={{ width: `${c.score * 100}%` }}
              />
            </div>
            <span className="w-10 text-right text-sm font-bold text-foreground">
              {c.score.toFixed(2)}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

function LogTab() {
  return (
    <div className="max-h-[400px] overflow-y-auto rounded-md bg-muted p-4">
      {LOG_LINES.map((line, i) => (
        <div
          key={i}
          className="border-b-2 border-gray-100 py-2 font-mono text-sm text-foreground"
        >
          {line}
        </div>
      ))}
    </div>
  )
}

// ── Main Component ────────────────────────────────────────────────────

export default function AnalyticsPanel({
  stats: _stats,
  events: _events,
  confidence,
}: AnalyticsPanelProps) {
  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Tabs defaultValue="stats" className="flex h-full flex-col">
        <TabsList className="w-full shrink-0">
          <TabsTrigger value="stats" className="flex-1">
            Stats
          </TabsTrigger>
          <TabsTrigger value="timeline" className="flex-1">
            Timeline
          </TabsTrigger>
          <TabsTrigger value="pose" className="flex-1">
            Pose
          </TabsTrigger>
          <TabsTrigger value="confidence" className="flex-1">
            Confidence
          </TabsTrigger>
          <TabsTrigger value="log" className="flex-1">
            Log
          </TabsTrigger>
        </TabsList>

        <div className="min-h-0 flex-1 overflow-y-auto">
          <TabsContent value="stats">
            <StatsTab />
          </TabsContent>

          <TabsContent value="timeline">
            <TimelineTab />
          </TabsContent>

          <TabsContent value="pose">
            <PoseTab />
          </TabsContent>

          <TabsContent value="confidence">
            <ConfidenceTab confidence={confidence} />
          </TabsContent>

          <TabsContent value="log">
            <LogTab />
          </TabsContent>
        </div>
      </Tabs>
    </div>
  )
}
