export type Network = {
  net_arch: number[]
  hyperparameters: { learning_rate: number; n_steps: number; batch_size: number; n_epochs: number }
}

export type TaskPreset = Network & {
  version: string
  name: string
  dimensions: number
  mode: 'goal' | 'v2' | 'trajectory' | 'motion' | 'flight'
  reference_observation_version: string | null
  steps: number
  timing: string | null
}

export type TaskDirectory = { default: string; tasks: TaskPreset[]; experiments: TaskPreset[] }

export function getDimensions(task: TaskPreset, fields: FormData | null) {
  return task.mode === 'trajectory' && fields?.get('route-mode') === 'position' ? 19 : task.dimensions
}

export function networkSizes(task: TaskPreset, network: Network, inputs: number) {
  const sizes = [inputs, ...network.net_arch]
  const hidden = network.net_arch.reduce((count, width, index) => count + (sizes[index] + 1) * width, 0)
  const last = sizes[sizes.length - 1]
  // Independent PPO MLPs. All actors learn log_std; the unified head omits bias.
  return { actor: hidden + last * 4 + 4 + (task.mode === 'flight' ? 0 : 4), critic: hidden + last + 1 }
}
