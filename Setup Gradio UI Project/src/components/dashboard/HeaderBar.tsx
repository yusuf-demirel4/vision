import { Settings, Plus } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { cn } from "@/lib/utils"

interface HeaderBarProps {
  gpuActive?: boolean
  trackerType?: string
  reidEnabled?: boolean
}

export default function HeaderBar({
  gpuActive = true,
  trackerType = "BoT-SORT",
  reidEnabled = true,
}: HeaderBarProps) {
  return (
    <header className="w-full h-16 bg-white px-6 flex items-center justify-between border-b-2 border-gray-100">
      {/* Left Section */}
      <div className="flex items-center gap-2">
        <span className="text-xl font-extrabold tracking-tight text-foreground">
          CourtVision
        </span>
        <Badge className="bg-accent text-accent-foreground">BETA</Badge>
      </div>

      {/* Center Section — desktop only */}
      <div className="hidden md:flex items-center gap-2">
        <Badge
          className={cn(
            "text-white",
            gpuActive ? "bg-emerald-500" : "bg-gray-400"
          )}
        >
          {gpuActive ? "GPU ACTIVE" : "GPU INACTIVE"}
        </Badge>
        <Badge className="bg-blue-500 text-white">{trackerType}</Badge>
        <Badge
          className={cn(
            "text-white",
            reidEnabled ? "bg-blue-500" : "bg-gray-400"
          )}
        >
          {reidEnabled ? "ReID ON" : "ReID OFF"}
        </Badge>
      </div>

      {/* Right Section */}
      <div className="flex items-center gap-2">
        <Button variant="ghost" size="icon">
          <Settings className="h-5 w-5" />
        </Button>
        <Button>
          <Plus className="h-5 w-5 mr-2" />
          New Session
        </Button>
      </div>
    </header>
  )
}
