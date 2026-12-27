import { t } from './i18n.ts'
import { getPreferences } from './preferences.ts'
import { useEffect, useRef, useState } from 'react'
import type { RefObject } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { aircraft } from './Aircraft.ts'
import { flightField, spaceGates, targetMarker } from './FlightField.ts'
import type { Snapshot } from './telemetry.ts'
import { sceneColors } from './sceneColors.ts'

export type CameraMode = 'perspective' | 'top' | 'follow'

export type SceneSettings = {
  camera: CameraMode
  revision: number
  worldAxes: boolean
  bodyAxes: boolean
  guidance: boolean
}

function axisLabel(text: string, color: THREE.Color, size: number) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 96
  const context = canvas.getContext('2d')!
  context.font = '600 54px monospace'
  context.textAlign = 'center'
  context.textBaseline = 'middle'
  context.fillStyle = color.getStyle()
  context.fillText(text, 48, 51)

  const texture = new THREE.CanvasTexture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false }))
  label.scale.set(size, size, 1)
  return label
}

function axes(length: number, labelSize: number, opacity: number) {
  const group = new THREE.Group()
  const names = ['X', 'Y', 'Z']
  const directions = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)]
  directions.forEach((direction, index) => {
    const color = new THREE.Color(sceneColors.axes[index])
    const end = direction.clone().multiplyScalar(length)
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), end]),
      new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }),
    )
    const label = axisLabel(names[index], color, labelSize)
    label.position.copy(end).addScaledVector(direction, labelSize * 0.45)
    group.add(line, label)
  })
  return group
}

function disposeScene(root: THREE.Object3D) {
  const geometries = new Set<THREE.BufferGeometry>()
  const materials = new Set<THREE.Material>()
  const textures = new Set<THREE.Texture>()
  root.traverse((item) => {
    if (item instanceof THREE.Mesh || item instanceof THREE.Line) geometries.add(item.geometry)
    if (item instanceof THREE.Mesh || item instanceof THREE.Line || item instanceof THREE.Sprite) {
      const values: THREE.Material[] = Array.isArray(item.material) ? item.material : [item.material]
      for (const material of values) {
        materials.add(material)
        if ('map' in material && material.map instanceof THREE.Texture) textures.add(material.map)
      }
    }
  })
  textures.forEach((texture) => texture.dispose())
  materials.forEach((material) => material.dispose())
  geometries.forEach((geometry) => geometry.dispose())
}

type SceneProps = {
  latest: RefObject<Snapshot | null>
  settings: SceneSettings
}

export function Scene({ latest, settings }: SceneProps) {
  const host = useRef<HTMLDivElement>(null)
  const preferences = useRef(settings)
  const [revision, retry] = useState(0)
  const [renderFailed, setRenderFailed] = useState(false)

  useEffect(() => { preferences.current = settings }, [settings])

  useEffect(() => {
    const element = host.current!
    const { quality, frameRate } = getPreferences()
    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: quality !== 'economy' })
    } catch {
      setRenderFailed(true)
      return
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, quality === 'economy' ? 1 : quality === 'high' ? 2.5 : 1.75))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1
    renderer.shadowMap.enabled = quality !== 'economy'
    renderer.shadowMap.type = THREE.PCFShadowMap
    renderer.domElement.setAttribute('aria-hidden', 'true')
    element.appendChild(renderer.domElement)

    const world = new THREE.Scene()
    world.background = new THREE.Color(sceneColors.sky)
    const fog = new THREE.FogExp2(sceneColors.sky, 0.116)
    world.fog = fog
    const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 100)
    camera.up.set(0, 0, 1)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.12
    controls.minDistance = 0.32
    controls.maxDistance = 14
    controls.maxPolarAngle = Math.PI / 2 + 0.04

    world.add(new THREE.HemisphereLight(0xf9f7ff, 0xb9bacc, 1.35))
    const sun = new THREE.DirectionalLight(0xfff8f0, 1.55)
    sun.position.set(2.5, -1.8, 6)
    sun.castShadow = true
    sun.shadow.mapSize.set(1024, 1024)
    sun.shadow.camera.left = -4
    sun.shadow.camera.right = 4
    sun.shadow.camera.top = 4
    sun.shadow.camera.bottom = -4
    sun.shadow.bias = -0.0008
    sun.shadow.normalBias = .004
    const rim = new THREE.DirectionalLight(0xe9e4ff, 1.10)
    rim.position.set(-3, 3, 1)
    world.add(sun, rim)

    const worldAxes = axes(0.72, 0.103, 0.77)
    worldAxes.position.z = 0.004
    world.add(flightField(), worldAxes)

    const drone = new THREE.Group()
    const bodyAxes = axes(0.29, 0.070, 1)
    drone.add(bodyAxes)
    drone.visible = false
    world.add(drone)

    const heightLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineDashedMaterial({ color: sceneColors.height, dashSize: 0.034, gapSize: 0.021, transparent: true, opacity: 0.67 }),
    )
    heightLine.geometry.setAttribute('lineDistance', new THREE.BufferAttribute(new Float32Array(2), 1))
    const projected = new THREE.Mesh(
      new THREE.RingGeometry(0.090, 0.097, 48),
      new THREE.MeshBasicMaterial({ color: sceneColors.height, transparent: true, opacity: 0.55, side: THREE.DoubleSide }),
    )
    heightLine.visible = projected.visible = false
    world.add(heightLine, projected)

    const goal = targetMarker()
    const aim = new THREE.Mesh(new THREE.OctahedronGeometry(.044),
      new THREE.MeshBasicMaterial({ color: sceneColors.aim, fog: false, toneMapped: false }))
    aim.visible = false
    world.add(aim)
    const guide = new THREE.Line(new THREE.BufferGeometry(),
      new THREE.LineDashedMaterial({ color: sceneColors.reference, dashSize: .08, gapSize: .042, toneMapped: false, fog: false }))
    guide.visible = false
    world.add(guide)
    const trailSize = 4096
    const trailPoints = new THREE.BufferAttribute(new Float32Array(trailSize * 3), 3)
    const trail = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', trailPoints),
      new THREE.LineBasicMaterial({ color: sceneColors.trail, fog: false, toneMapped: false }))
    trail.frustumCulled = false
    let trailLength = 0
    goal.visible = trail.visible = false
    world.add(goal, trail)

    let model: ReturnType<typeof aircraft> | undefined
    let gateOverlay = spaceGates()
    let modelSession: string | undefined
    let applied: Snapshot | null = null
    let cameraRevision = -1
    let worldVisible: boolean | undefined
    let bodyVisible: boolean | undefined
    const pan = new THREE.Vector3()
    let frame = 0

    function resize() {
      const width = Math.max(1, element.clientWidth)
      const height = Math.max(1, element.clientHeight)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
      renderer.setSize(width, height, false)
      cameraRevision = -1
    }

    function setCamera(mode: CameraMode) {
      const state = latest.current
      const center = state?.position_world ?? [0, 0, 1]
      controls.reset()
      const start = new THREE.Vector3().fromArray(center)
      const target = state?.policy && mode !== 'follow' ? new THREE.Vector3().fromArray(state.policy.target_position_m) : start
      const route = state?.policy?.tracking?.total ? state.policy.tracking.guide_m : undefined
      fog.density = route && mode !== 'follow' ? .033 : .116
      if (route && mode !== 'follow') {
        const bounds = new THREE.Box3().expandByPoint(start)
        for (const p of route) bounds.expandByPoint(new THREE.Vector3(...p))
        start.copy(bounds.min)
        target.copy(bounds.max)
      }
      const margin = mode === 'follow' ? .52 : .595
      const halfAngle = THREE.MathUtils.degToRad(camera.fov / 2)
      let distance = (start.distanceTo(target) / 2 + margin) / Math.sin(halfAngle) / Math.min(camera.aspect, 1)
      controls.target.copy(start).lerp(target, 0.5)
      const direction = mode === 'top' ? new THREE.Vector3(0, -0.001, 1) : new THREE.Vector3(1, -1.3, 1.19)
      if (route && mode !== 'follow') {
        // Fit both screen dimensions. View a straight leg broadside, independent of its bearing.
        const axis = new THREE.Vector3().fromArray(route.at(-1)!).sub(new THREE.Vector3().fromArray(route[0]))
        if (mode !== 'top' && axis.lengthSq() > .001) {
          axis.normalize()
          direction.set(axis.y, -axis.x, .92)
        }
        const forward = direction.normalize()
        const horizontal = new THREE.Vector3().crossVectors(camera.up, forward).normalize()
        const vertical = new THREE.Vector3().crossVectors(forward, horizontal)
        distance = 0
        for (const p of [...route, center]) {
          const point = new THREE.Vector3().fromArray(p).sub(controls.target)
          const width = (Math.abs(point.dot(horizontal)) + margin) / camera.aspect
          const height = Math.abs(point.dot(vertical)) + margin
          distance = Math.max(distance, point.dot(forward) + Math.max(width, height)/Math.tan(halfAngle))
        }
      }
      camera.position.copy(controls.target).addScaledVector(direction.normalize(),
        Math.min(controls.maxDistance, distance))
      controls.update()
    }

    const lost = () => { cancelAnimationFrame(frame); setRenderFailed(true) }
    renderer.domElement.addEventListener('webglcontextlost', lost)
    let previous = -Infinity
    function render(now: number) {
      if (frameRate && now - previous < 1000 / frameRate - .75) {
        frame = requestAnimationFrame(render)
        return
      }
      previous = now
      const current = preferences.current
      const resetView = cameraRevision !== current.revision
      if (resetView) {
        cameraRevision = current.revision
        setCamera(current.camera)
      }
      if (worldVisible !== current.worldAxes) worldAxes.visible = worldVisible = current.worldAxes
      if (bodyVisible !== current.bodyAxes) bodyAxes.visible = bodyVisible = current.bodyAxes

      const sample = latest.current
      goal.visible = trail.visible = current.guidance && Boolean(sample?.policy)
      guide.visible = current.guidance && Boolean(sample?.policy?.tracking?.total)
      gateOverlay.group.visible = guide.visible
      const guidancePoint = sample?.policy?.tracking?.guidance_position_m
      aim.visible = Boolean(guide.visible && guidancePoint &&
        guidancePoint.some((coord, i) => Math.abs(coord - sample!.policy!.target_position_m[i]) > .001))
      if (sample === null && applied !== null) {
        drone.visible = heightLine.visible = projected.visible = false
        applied = null
        delete element.dataset.renderedTick
        delete element.dataset.renderedPosition
        delete element.dataset.renderedAttitude
        delete element.dataset.renderedRotorPositions
      }
      if (sample !== null && sample !== applied) {
        if (modelSession !== sample.session_id) {
          if (model) {
            drone.remove(model.body)
            disposeScene(model.body)
          }
          model = aircraft(sample)
          modelSession = sample.session_id
          drone.add(model.body)
          delete element.dataset.renderedRotorPositions
        }
        if (model && !element.dataset.renderedRotorPositions) {
          const { hubs, body } = model
          element.dataset.renderedRotorPositions = JSON.stringify(hubs.map(rotor =>
            rotor.position.clone().add(body.position).toArray(),
          ))
        }
        const restart = applied?.session_id !== sample.session_id || applied.policy?.episode !== sample.policy?.episode
        if (restart) {
          trailLength = 0
          const tracking = sample.policy?.tracking
          world.remove(gateOverlay.group)
          disposeScene(gateOverlay.group)
          gateOverlay = spaceGates(tracking)
          gateOverlay.group.visible = guide.visible
          world.add(gateOverlay.group)
          const route = tracking?.guide_m
          if (route) {
            guide.geometry.dispose()
            guide.geometry = new THREE.BufferGeometry().setFromPoints(route.map(p => new THREE.Vector3(...p)))
            guide.computeLineDistances()
          }
          setCamera(current.camera)
        } else if (current.camera === 'follow' && !resetView) {
          pan.fromArray(sample.position_world).sub(drone.position)
          camera.position.add(pan)
          controls.target.add(pan)
        }
        if (sample.policy?.tracking?.crossed_gates !== applied?.policy?.tracking?.crossed_gates) {
          gateOverlay.markPassed(sample.policy?.tracking?.crossed_gates ?? 0)
        }
        if (sample.policy) {
          goal.position.fromArray(sample.policy.target_position_m)
          if (guidancePoint) aim.position.fromArray(guidancePoint)
          goal.rotation.z = sample.policy.target_yaw_rad
          if (trailLength === trailSize) {
            // Decimate old points rather than dropping the entire start of a long flight.
            for (let i = 1; i < trailSize / 2; i++) trailPoints.copyAt(i, trailPoints, i * 2)
            trailLength = trailSize / 2
          }
          trailPoints.setXYZ(trailLength++, ...sample.position_world)
          trailPoints.needsUpdate = true
          trail.geometry.setDrawRange(0, trailLength)
        }
        drone.position.fromArray(sample.position_world)
        drone.quaternion.fromArray(sample.orientation_xyzw).normalize()
        drone.visible = heightLine.visible = projected.visible = true

        const line = heightLine.geometry.getAttribute('position')
        const [x, y, z] = sample.position_world
        line.setXYZ(0, x, y, 0.006)
        line.setXYZ(1, x, y, z)
        line.needsUpdate = true
        heightLine.geometry.computeBoundingSphere()
        const distances = heightLine.geometry.getAttribute('lineDistance')
        distances.setX(1, Math.abs(z - 0.006))
        distances.needsUpdate = true
        projected.position.set(x, y, 0.006)

        model?.update(sample, restart ? null : applied)
        applied = sample
        element.dataset.renderedTick = String(sample.tick)
        element.dataset.renderedPosition = JSON.stringify(sample.position_world)
        element.dataset.renderedAttitude = JSON.stringify(sample.orientation_xyzw)
      }
      controls.update()
      renderer.render(world, camera)
      frame = requestAnimationFrame(render)
    }

    const observer = new ResizeObserver(resize)
    observer.observe(element)
    resize()
    frame = requestAnimationFrame(render)

    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      controls.dispose()
      disposeScene(world)
      sun.shadow.dispose()
      renderer.domElement.removeEventListener('webglcontextlost', lost)
      renderer.dispose()
      renderer.domElement.remove()
      delete element.dataset.renderedTick
      delete element.dataset.renderedPosition
      delete element.dataset.renderedAttitude
      delete element.dataset.renderedRotorPositions
    }
  }, [latest, revision])

  return (
    <div ref={host} className="scene-canvas" data-testid="scene-canvas" aria-label={t("实时三维场景")}>
      {renderFailed && <div className="scene-error" role="status">{t("三维渲染不可用，遥测仍可读取。")}
        <button className="action-button" onClick={() => { setRenderFailed(false); retry(n => n + 1) }}>{t("重新加载三维视图")}</button></div>}
    </div>
  )
}
