import { t, tr } from './i18n.ts'
import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { errorText, patch, post, remove } from './api.ts'
import type { Grouping, RunFilters, RunMetadata } from './trainingManagement.ts'
import { managementRoot, runRoot } from './trainingManagement.ts'

const filters = [
  ['all', '全部训练'], ['running', '运行中'], ['paused', '已暂停'],
  ['completed', '已完成'], ['interrupted', '已中断'], ['trash', '回收站'],
] as const

type Labels = { categories: Grouping[]; groups: Grouping[] }

function optionValue(value: FormDataEntryValue | null): number | null {
  return value ? Number(value) : null
}

export function RunFilterFields({ value, update, categories, groups }: Labels & {
  value: RunFilters
  update: (value: RunFilters) => void
}) {
  return <>
    <div className="operation-tabs run-filter-tabs" role="group" aria-label={t("训练状态")}>
      {filters.map(([scope, name]) => <button type="button" key={scope} aria-pressed={value.scope === scope}
        onClick={() => update({ ...value, scope })}>{tr(name)}</button>)}
    </div>
    <div className="typed-form run-filters">
      <label>{t("名称或实验编号")}
        <input type="search" maxLength={128} value={value.search} onChange={(event) => update({ ...value, search: event.currentTarget.value })} />
      </label>
      <div className="form-columns">
        <label>{t("算法")}<select value={value.algo} onChange={(event) => update({ ...value, algo: event.currentTarget.value as RunFilters['algo'] })}>
          <option value="">{t("全部")}</option><option value="ppo">PPO</option><option value="sac">SAC</option>
        </select></label>
        <label>{t("排序")}<select value={value.sort} onChange={(event) => update({ ...value, sort: event.currentTarget.value as RunFilters['sort'] })}>
          <option value="created_at">{t("创建时间")}</option><option value="step">{t("训练步数")}</option>
        </select></label>
        <label>{t("分类")}<select value={value.category} onChange={(event) => update({ ...value, category: event.currentTarget.value })}>
          <option value="">{t("全部分类")}</option>{categories.map((item) => <option key={item.id} value={item.id}>{tr(item.name)}</option>)}
        </select></label>
        <label>{t("实验系列")}<select value={value.group} onChange={(event) => update({ ...value, group: event.currentTarget.value })}>
          <option value="">{t("全部系列")}</option>{groups.map((item) => <option key={item.id} value={item.id}>{tr(item.name)}</option>)}
        </select></label>
      </div>
    </div>
  </>
}

function GroupingEditor({ kind, items, reload }: { kind: 'categories' | 'groups'; items: Grouping[]; reload: () => void }) {
  const [selected, select] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const item = items.find((value) => value.id === selected)
  const noun = kind === 'categories' ? '分类' : '实验系列'
  const path = `${managementRoot}/${kind}`

  async function mutate(operation: () => Promise<unknown>) {
    setBusy(true)
    setError(null)
    try {
      await operation()
      reload()
    } catch (failure) {
      setError(errorText(failure))
    } finally {
      setBusy(false)
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const name = String(new FormData(form).get('name')).trim()
    if (!name) return
    await mutate(async () => {
      const result = item ? await patch<Grouping>(`${path}/${item.id}`, { name }) : await post<Grouping>(path, { name })
      select(result.id)
      form.reset()
    })
  }

  return <form className="typed-form grouping-form" onSubmit={(event) => void submit(event)}>
    <label>{noun}<select value={item?.id ?? ''} onChange={(event) => {
      select(event.currentTarget.value ? Number(event.currentTarget.value) : null)
      setError(null)
    }} disabled={busy}>
      <option value="">{t("新建")}{noun}</option>
      {items.map((option) => <option key={option.id} value={option.id}>{option.name}</option>)}
    </select></label>
    <label>{noun}{t("名称")}<input name="name" key={item?.id ?? 'new'} defaultValue={item?.name ?? ''} required maxLength={80} /></label>
    <div className="job-actions">
      <button className="action-button" type="submit" disabled={busy}>{tr(item ? '保存名称' : `创建${noun}`)}</button>
      {item && kind === 'categories' && <button className="action-button" type="button" disabled={busy}
        onClick={() => void mutate(async () => { await remove(`${path}/${item.id}`); select(null) })}>{t("删除空分类")}</button>}
    </div>
    {error && <p className="form-feedback error" role="alert">{tr(error)}</p>}
  </form>
}

export function GroupingManagement({ categories, groups, reload }: Labels & { reload: () => void }) {
  return <details className="training-advanced organization-settings">
    <summary>{t("管理分类与实验系列")}</summary>
    <GroupingEditor kind="categories" items={categories} reload={reload} />
    <GroupingEditor kind="groups" items={groups} reload={reload} />
  </details>
}

export function MetadataFields({ run, categories, groups }: Labels & { run?: RunMetadata }) {
  return <>
    <label>{t("实验名称")}<input name="display_name" defaultValue={run?.display_name ?? ''} maxLength={120} /></label>
    <div className="form-columns">
      <label>{t("分类")}<select name="category_id" key={categories.map((item) => item.id).join(",")} defaultValue={run?.category_id ?? ''}>
        <option value="">{t("未分类")}</option>{categories.map((item) => <option key={item.id} value={item.id}>{tr(item.name)}</option>)}
      </select></label>
      <label>{t("实验系列")}<select name="group_id" key={groups.map((item) => item.id).join(",")} defaultValue={run?.group_id ?? ''}>
        <option value="">{t("未加入")}</option>{groups.map((item) => <option key={item.id} value={item.id}>{tr(item.name)}</option>)}
      </select></label>
    </div>
  </>
}

export function metadataFromForm(form: FormData) {
  return {
    display_name: String(form.get('display_name') ?? '').trim() || null,
    category_id: optionValue(form.get('category_id')),
    group_id: optionValue(form.get('group_id')),
  }
}

export function RunProperties({ run, categories, groups, reload }: Labels & {
  run: RunMetadata & { id: string }
  reload: () => void
}) {
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const metadata = metadataFromForm(new FormData(event.currentTarget))
    setPending(true)
    setError(null)
    try {
      await patch(`${runRoot}/${encodeURIComponent(run.id)}`, metadata)
      reload()
    } catch (failure) {
      setError(errorText(failure))
    } finally {
      setPending(false)
    }
  }

  return <details className="training-advanced organization-settings">
    <summary>{t("编辑名称与归类")}</summary>
    <form className="typed-form" onSubmit={(event) => void submit(event)}>
      <MetadataFields run={run} categories={categories} groups={groups} />
      {error && <p className="form-feedback error" role="alert">{tr(error)}</p>}
      <div className="job-actions"><button className="action-button" type="submit" disabled={pending}>{t("保存实验信息")}</button></div>
    </form>
  </details>
}

export function ConfirmRunAction({ run, statusLabel, mode, close, action }: {
  run: RunMetadata & { id: string; step: number }
  statusLabel: string
  mode: 'trash' | 'purge'
  close: () => void
  action: () => Promise<void>
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [confirmed, setConfirmed] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const purge = mode === 'purge'

  useEffect(() => {
    const dialog = ref.current
    dialog?.showModal()
    return () => dialog?.close()
  }, [])

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (pending || (purge && (confirmed !== run.id || Boolean(run.child_count)))) return
    setPending(true)
    try {
      await action()
      close()
    } catch (failure) {
      setError(errorText(failure))
      setPending(false)
    }
  }

  return <dialog className="operation-panel run-confirm-dialog" ref={ref} aria-labelledby="run-confirm-title" onCancel={(event) => {
    event.preventDefault()
    if (!pending) close()
  }}>
    <h2 id="run-confirm-title">{tr(purge ? '永久删除实验' : '移入回收站')}</h2>
    <form className="typed-form" onSubmit={(event) => void submit(event)}>
      <dl className="run-facts">
        <div><dt>{t("实验")}</dt><dd>{run.display_name || run.id}{run.display_name && <code>{run.id}</code>}</dd></div>
        <div><dt>{t("状态")}</dt><dd>{statusLabel} · {run.step.toLocaleString('zh-CN')} {t("步")}</dd></div>
        <div><dt>{t("数据目录")}</dt><dd><code>{run.run_dir ?? '—'}</code></dd></div>
        <div><dt>{t("子实验")}</dt><dd>{run.child_count ?? '—'}</dd></div>
      </dl>
      {purge && <label>{t("输入完整实验编号以确认")}
        <input value={confirmed} onChange={(event) => setConfirmed(event.currentTarget.value)} autoComplete="off" required />
      </label>}
      {purge && !!run.child_count && <p className="form-feedback warning" role="status">{t("仍有子实验引用此实验。")}</p>}
      {error && <p className="form-feedback error" role="alert">{tr(error)}</p>}
      <div className="job-actions">
        <button className="action-button" type="button" onClick={close} disabled={pending}>{t("取消")}</button>
        <button className="action-button danger" type="submit" disabled={pending || (purge && (confirmed !== run.id || Boolean(run.child_count)))}>
          {tr(pending ? '正在处理…' : purge ? '永久删除' : '确认移入回收站')}
        </button>
      </div>
    </form>
  </dialog>
}
