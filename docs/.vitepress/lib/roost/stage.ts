import { type Ref, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue'

import { Marks }                          from '../canvas/marks.ts'
import { Stage }                          from '../canvas/stage.ts'
import { Tones }                          from '../canvas/tones.ts'
import source                             from '../rendered/identity.json' with { type: 'json' }
import { BASE_FACING, type CameraMode }   from './camera.ts'
import { ROOST }                          from './flight.ts'
import { Roost3DPart, type Roost3DReading } from './projection.ts'

/**
 * Mounts the interactive 3D roost canvas stage inside `host`, exposing live
 * readings, camera mode selection, and drag-to-orbit controls.
 */
export function useRoost3D(): {
  drag    : (dfacing: number, dpitch: number) => void
  host    : Ref<HTMLElement | undefined>
  reading : Ref<Roost3DReading>
  setMode : (mode: CameraMode) => void
} {
  const host    = ref<HTMLElement>()
  const reading = shallowRef<Roost3DReading>({
    facing       : BASE_FACING,
    height       : ROOST.height,
    high         : ROOST.height + 20,
    ledHeight    : ROOST.height,
    low          : ROOST.height - 20,
    pitch        : 0.6,
    polarization : null,
    seconds      : 0,
    spacing      : ROOST.spacing,
    spread       : null
  })
  let part  : Roost3DPart | undefined
  let stage : Stage | undefined
  onMounted(() => {
    const tones = new Tones(source)
    part  = new Roost3DPart(next => { reading.value = next }, Marks.traced(tones, source), tones)
    stage = new Stage(host.value!, [part], { pinned: false })
  })
  onBeforeUnmount(() => stage?.destroy())
  return {
    drag    : (dfacing, dpitch) => { part?.drag(dfacing, dpitch); stage?.repaint() },
    host,
    reading,
    setMode : mode => { part?.setMode(mode); stage?.repaint() }
  }
}
