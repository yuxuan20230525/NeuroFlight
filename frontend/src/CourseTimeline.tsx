import { t, tr } from './i18n.ts'
import { useState } from 'react'
import { useApi } from './api.ts'
import { missionNames, type Mission } from './flightTask.ts'
import { scoreValue } from './trainingScoring.ts'
import type { CourseStage } from './trainingTaskV2.ts'

type Gear = {
  stage: CourseStage
  level: number
  state: 'passed' | 'current' | 'final' | 'future'
  first_step: number | null
  last_step: number | null
  speed_m_s: number
  race_speed_m_s: number | null
  yaw_limit_deg: number
  sim_seconds: number
  episodes: number
  successes: number
  tasks: Partial<Record<Mission, { episodes: number; successes: number }>>
}

type Timeline = { available: boolean; gears: Gear[]; through_step?: number }

const states = { passed: '已通过', current: '当前档位', final: '完训档位', future: '待进入' }
const count = (value: number | null) => value?.toLocaleString('zh-CN') ?? '未记录'

function gearKey(gear: Gear) {
  return gear.stage + gear.level
}

export function CourseTimeline({ runId, active }: { runId: string; active: boolean }) {
  const { value, error, reload } = useApi<Timeline>(
    '/api/training/runs/' + encodeURIComponent(runId) + '/timeline', active ? 30000 : undefined)
  const [choice, setChoice] = useState<string | null>(null)
  if (error && !value) return <p className="form-feedback warning">
    {t("课程历史读取失败。")} <button type="button" className="run-link" onClick={reload}>{t("重试")}</button>
  </p>
  if (!value?.available || !value.gears.length) return null
  const current = value.gears.find(g => g.state === 'current' || g.state === 'final')
  const selected = value.gears.find(g => gearKey(g) === choice) ?? current ?? value.gears.at(-1)!
  return <section className="course-history" aria-label={t("课程晋级记录")}>
    <header><h3>{t("课程晋级")}</h3><span>{t("按已结束回合统计")}</span></header>
    <div className="course-stages">
      {Array.from(new Set(value.gears.map(g => g.stage))).map(stage => <div className="course-stage" key={stage}>
        <strong>{stage} {t("阶段")}</strong>
        <div>
          {value.gears.filter(gear => gear.stage === stage).map(gear =>
            <button type="button" key={gearKey(gear)} data-state={gear.state}
              aria-pressed={gear === selected} onClick={() => setChoice(gearKey(gear))}
              aria-label={tr(stage + ' 阶段第 ' + (gear.level + 1) + ' 档 · ' + states[gear.state])}>
              <span className="course-state-mark" aria-hidden="true">{gear.state === 'passed' ? '✓' : gear.level + 1}</span>
              <span>{gear.level + 1} {t("档")}</span>
              <small>{gear.episodes ? Math.round(gear.successes * 100 / gear.episodes) + '%' : states[gear.state]}</small>
            </button>)}
        </div>
      </div>)}
    </div>
    <div className="course-details">
      <h4>{selected.stage} {t("阶段 · 第")} {selected.level + 1} {t("档")} <span>{states[selected.state]}</span></h4>
      <dl className="run-facts">
        <div><dt>{t("进入步数")}</dt><dd>{count(selected.first_step)}</dd></div>
        <div><dt>{tr(selected.state === 'passed' ? '最后结束步数' : '最近结束步数')}</dt><dd>{count(selected.last_step)}</dd></div>
        <div><dt>{t("联合通过")}</dt><dd>{tr(selected.episodes ? count(selected.successes) + ' / ' + count(selected.episodes) : '暂无样本')}</dd></div>
        <div><dt>{t("累计仿真时长")}</dt><dd>{selected.episodes ? scoreValue(selected.sim_seconds, 's') : '—'}</dd></div>
        <div><dt>{t("跟踪限速")}</dt><dd>{scoreValue(selected.speed_m_s, 'm/s')}</dd></div>
        {selected.race_speed_m_s != null && <div><dt>{t("穿越限速")}</dt><dd>{scoreValue(selected.race_speed_m_s, 'm/s')}</dd></div>}
        <div><dt>{t("航向采样上限")}</dt><dd>±{selected.yaw_limit_deg}°</dd></div>
      </dl>
      {Object.keys(selected.tasks).length > 0 && <div className="course-task-counts">
        {(Object.keys(missionNames) as Mission[]).map(task => {
          const group = selected.tasks[task]
          return group && <span key={task}>{tr(missionNames[task])} <b>{group.successes}/{group.episodes}</b></span>
        })}
      </div>}
    </div>
  </section>
}
