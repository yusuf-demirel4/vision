import React from "react"
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Upload,
} from "lucide-react"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import {
  Select,
  SelectTrigger,
  SelectValue,
  SelectContent,
  SelectItem,
} from "@/components/ui/select"

interface VideoPanelProps {
  isProcessing?: boolean
  currentFrame?: number
  totalFrames?: number
  fps?: number
  targetId?: number | null
  jerseyNumber?: string | null
}

export default function VideoPanel({
  isProcessing = false,
  currentFrame = 450,
  totalFrames = 1000,
  fps = 30,
  targetId = 23,
  jerseyNumber = "7",
}: VideoPanelProps) {
  const [hasVideo, setHasVideo] = React.useState(false)
  const [isPlaying, setIsPlaying] = React.useState(false)
  const [playbackSpeed, setPlaybackSpeed] = React.useState("1")

  const progressPercent =
    totalFrames > 0 ? (currentFrame / totalFrames) * 100 : 0

  return (
    <div className="flex h-full flex-col gap-4">
      {/* ── Video Display Area ────────────────────────────── */}
      <div className="relative flex flex-1 items-center justify-center overflow-hidden rounded-lg bg-gray-900">
        {hasVideo ? (
          <>
            {/* Placeholder video content */}
            <div className="flex flex-col items-center gap-3 text-gray-500">
              <Play className="h-16 w-16" />
              <span className="text-sm font-medium tracking-wide">
                Video loaded — press play
              </span>
            </div>

            {/* ── Overlay Badges ─────────────────────────── */}
            {/* Top-left: status */}
            <Badge
              className={cn(
                "absolute left-3 top-3 select-none",
                "bg-emerald-500 text-white hover:bg-emerald-600"
              )}
            >
              {isProcessing ? "Processing" : "Live"}
            </Badge>

            {/* Top-right: FPS */}
            <Badge
              className="absolute right-3 top-3 select-none bg-blue-500 text-white hover:bg-blue-600"
            >
              FPS: {fps}
            </Badge>

            {/* Bottom-left: target info */}
            {targetId !== null && jerseyNumber !== null && (
              <Badge
                className="absolute bottom-3 left-3 select-none bg-amber-500 text-white hover:bg-amber-600"
              >
                Target #{targetId} — Jersey: {jerseyNumber}
              </Badge>
            )}
          </>
        ) : (
          /* ── Upload Zone ──────────────────────────────── */
          <button
            type="button"
            onClick={() => setHasVideo(true)}
            className="flex h-64 w-full max-w-md cursor-pointer flex-col items-center justify-center gap-4 rounded-lg border-2 border-dashed border-gray-300 bg-transparent transition-colors duration-200 hover:border-primary hover:bg-gray-800/40"
          >
            <Upload className="h-10 w-10 text-gray-400" />
            <span className="text-sm font-medium tracking-wide text-gray-400">
              Drop video here or click to upload
            </span>
          </button>
        )}
      </div>

      {/* ── Bottom Control Bar ─────────────────────────── */}
      <div className="flex flex-col gap-3">
        {/* Progress bar */}
        <div className="h-2 w-full overflow-hidden rounded-full bg-gray-200">
          <div
            className="h-full rounded-full bg-primary transition-all duration-300"
            style={{ width: `${progressPercent}%` }}
          />
        </div>

        {/* Controls row */}
        <div className="flex items-center gap-3">
          {/* Play / Pause */}
          <Button
            size="icon"
            className="h-12 w-12 rounded-md bg-primary text-white hover:bg-blue-600 hover:scale-105"
            onClick={() => setIsPlaying((prev) => !prev)}
          >
            {isPlaying ? (
              <Pause className="h-5 w-5" />
            ) : (
              <Play className="h-5 w-5" />
            )}
          </Button>

          {/* Skip backward */}
          <Button
            variant="secondary"
            size="icon"
            className="h-12 w-12 rounded-md"
          >
            <SkipBack className="h-5 w-5" />
          </Button>

          {/* Skip forward */}
          <Button
            variant="secondary"
            size="icon"
            className="h-12 w-12 rounded-md"
          >
            <SkipForward className="h-5 w-5" />
          </Button>

          {/* Frame counter */}
          <span className="ml-2 text-sm font-semibold tracking-tight text-foreground">
            Frame {currentFrame} / {totalFrames}
          </span>

          {/* Spacer */}
          <div className="flex-1" />

          {/* Playback speed */}
          <Select value={playbackSpeed} onValueChange={setPlaybackSpeed}>
            <SelectTrigger className="h-10 w-24 bg-gray-100 text-sm">
              <SelectValue placeholder="Speed" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="0.5">0.5x</SelectItem>
              <SelectItem value="1">1x</SelectItem>
              <SelectItem value="2">2x</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </div>
    </div>
  )
}
