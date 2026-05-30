import HeaderBar from "@/components/dashboard/HeaderBar"
import VideoPanel from "@/components/dashboard/VideoPanel"
import AnalyticsPanel from "@/components/dashboard/AnalyticsPanel"

export default function App() {
  return (
    <div className="flex h-screen flex-col bg-background">
      {/* ── Top Bar ──────────────────────────────────────────── */}
      <HeaderBar />

      {/* ── Main Content: 50/50 split ────────────────────────── */}
      <main className="flex min-h-0 flex-1 flex-col md:flex-row">
        {/* Left Pane — Video */}
        <section className="flex-1 min-h-0 p-4 md:p-6">
          <VideoPanel />
        </section>

        {/* Divider (desktop only) */}
        <div className="hidden md:block w-px bg-gray-100" />

        {/* Right Pane — Analytics */}
        <section className="flex-1 min-h-0 bg-muted p-4 md:p-6">
          <AnalyticsPanel />
        </section>
      </main>
    </div>
  )
}