// Dashboard HTML is replaced by SSE. Keep replay position local to this browser.
function neuralInspector() {
  let trace, cursor = null
  const pct = n => (n * 100).toFixed(1) + '%'
  const label = name => name.replaceAll('_', ' ')
  function add(parent, tag, text, cls) {
    const node = document.createElement(tag)
    node.textContent = text
    if (cls) node.className = cls
    parent.append(node)
    return node
  }
  function heat(parent, name, values, limit = 128) {
    const row = add(parent, 'div', '', 'ni-heat')
    add(row, 'span', name)
    values.forEach((v, i) => {
      const cell = add(row, 'i', '')
      cell.title = name + ' [' + i + '] = ' + v
      cell.style.background = v < 0 ? 'var(--cyan)' : 'var(--purple)'
      cell.style.opacity = .08 + .92 * Math.min(1, Math.abs(v) / limit)
    })
  }
  function bars(parent, labels, values, policy) {
    labels.forEach((name, i) => {
      const row = add(parent, 'div', '', 'ni-bar')
      const allowed = !policy || policy.allowed[i]
      add(row, 'span', label(name), policy?.applied === name ? 'ok' : '')
      const track = add(row, 'div', '')
      if (allowed) add(track, 'i', '').style.width = pct(values[i])
      add(row, 'span', allowed ? pct(values[i]) : 'masked')
      if (policy) row.title = 'Raw int8 logit ' + policy.logits[i]
    })
  }
  return function mount(focus) {
    const panel = document.getElementById('neural')
    if (!panel) return
    if (trace !== panel.dataset.trace) {
      trace = panel.dataset.trace
      cursor = null
    }
    const events = JSON.parse(panel.dataset.events)
    if (!Array.isArray(events) || !events.length) return
    const end = events.length - 1
    const running = panel.dataset.outcome === 'running'
    const nav = add(panel, 'div', '', 'ni-nav')
    const back = add(nav, 'button', '‹')
    back.id = 'neural-back'
    back.setAttribute('aria-label', 'Previous event')
    const range = add(nav, 'input', '')
    range.id = 'neural-range'
    range.type = 'range'
    range.min = 0
    range.max = end
    range.setAttribute('aria-label', 'Controller event')
    const next = add(nav, 'button', '›')
    next.id = 'neural-next'
    next.setAttribute('aria-label', 'Next event')
    const follow = add(nav, 'button', running ? 'Live' : 'Latest')
    follow.id = 'neural-follow'
    const title = add(panel, 'div', '', 'ni-title')
    const body = add(panel, 'div', '', 'ni-body')
    function draw(position) {
      cursor = position
      const i = Math.min(position ?? end, end)
      const event = events[i]
      range.value = i
      back.disabled = i === 0
      next.disabled = i === end
      follow.className = cursor == null ? 'active' : ''
      follow.setAttribute('aria-pressed', String(cursor == null))
      title.textContent = [`Event ${i+1} / ${events.length}`, event.step ? 'Step ' + event.step : event.kind === 'Episode' && 'Final step',
        event.kind, '+' + event.ms + ' ms', cursor != null ? 'Replay' : running ? 'Live' : panel.dataset.outcome].filter(Boolean).join(' · ')
      body.replaceChildren()
      function layer(name, active) {
        const box = add(body, 'div', '', active ? 'ni-layer current' : 'ni-layer')
        add(box, 'strong', name)
        return box
      }
      const intake = events[0]
      if (intake.kind !== 'Intake') return
      const perception = layer('L0 · Perception', i === 0)
      add(perception, 'div', 'Novelty ' + pct(intake.novelty) + ' · ' + (intake.archetype ? label(intake.archetype) : 'No archetype'))
      bars(perception, ['Read only','Diagnostic','Correction'], intake.probes)
      const gates = layer('L1 · Context gates', i === 0)
      bars(gates, ['Repository','History','Fan out','Deep tier'], intake.gates)
      add(gates, 'div', `${intake.lessons} lessons · ${intake.memoryBytes} bytes recalled`)
      const past = events.slice(0, i+1)
      const policy = past.findLast(e => e.kind === 'Policy')
      if (!policy) return
      const step = past.filter(e => e.step === policy.step)
      const result = step.find(e => e.kind === 'Step end')
      const state = layer('L2 · Recurrent state', event === result)
      heat(state, 'Hidden', policy.latent)
      heat(state, 'Cells', policy.cells, 32768)
      if (result) heat(state, 'After', result.after)
      const feedback = result?.feedback
      const scores = (name, prediction, target) => add(state, 'div',
        name + ' ' + pct(prediction) + (target == null ? '' : ' → target ' + pct(target)))
      scores('Stall', policy.stall, feedback?.stall_target)
      if (policy.trunc != null) scores('Truncation', policy.trunc, feedback?.trunc_target)
      if (feedback) {
        const change = feedback.parameter_delta
        add(state, 'div', 'Prediction error ' + pct(feedback.surprise) + ' · ' +
          (change == null ? 'Learning off' : 'Parameter Δ ' + change.toPrecision(3)))
        add(state, 'div', 'Targets reflect tool and token pressure. Δ is the size of the weight and bias update.', 'ni-note')
      } else if (result && 'feedback' in result) {
        add(state, 'div', 'No training signal on this step', 'ni-note')
      }
      if (event.kind === 'Episode') {
        const learned = past.filter(e => e.feedback)
        if (learned.length) {
          const error = learned.reduce((sum,e) => sum + e.feedback.surprise, 0) / learned.length
          const changed = learned.filter(e => e.feedback.parameter_delta > 0).length
          add(state, 'div', `Turn · parameters changed on ${changed}/${learned.length} steps with feedback · mean prediction error ${pct(error)}`)
        }
      }
      if (policy.cortex) {
        const cortex = layer('Neocortex · Repeat prediction', event === policy)
        const c = policy.cortex
        add(cortex, 'div', label(c.previous) + ' → ' + label(c.current))
        add(cortex, 'div', `Connection strength ${c.permanence}/6 · ${c.connected ? 'Repeat predicted' : 'Below threshold'}`)
        add(cortex, 'div', `Diagnosis gain ${c.gain} · score adjustment +${c.offset}`)
        const update = event.consolidation
        if (update) add(cortex, 'div', `Turn end · ${update.reinforced} strengthened · ${update.weakened} weakened · ${update.connected} connected`)
        add(cortex, 'div', 'A pattern needs three turns of evidence. Adjust gain in the Agent panel for the next step.', 'ni-note')
      }
      const decision = layer('L3 · Action policy', event === policy)
      heat(decision, 'Hidden', policy.hidden)
      add(decision, 'div', 'Cyan − / purple + · Hover for raw values', 'ni-note')
      bars(decision, policy.arms, policy.probs, policy)
      add(decision, 'div', 'Predicted ' + label(policy.predicted) + ' · ' + (policy.applied ? 'Applied ' + label(policy.applied) : 'Abstained'))
      if (result?.weightDelta) add(decision, 'div', 'Step weight Δ (L2 norm) ' + result.weightDelta.toPrecision(3))
      if (policy.partition || policy.veto) add(decision, 'div', 'L3b · ' + (policy.veto ? 'Fan-out vetoed' : policy.partition))
      const tool = layer('L4 · Tool gate', event.kind === 'Tool gate')
      const episode = event.kind === 'Episode'
      const verdicts = (episode ? past : step).filter(e => e.kind === 'Tool gate')
      for (const v of verdicts) add(tool, 'div', `Step ${v.step} · ${v.gate}`)
      if (!verdicts.length) add(tool, 'div', result ? result.gatesChecked + ' checks' : 'No checks yet')
      const critic = layer('L5 · Episode critic', episode)
      if (episode) {
        add(critic, 'div', 'Reward ' + (event.reward > 0 ? '+' : '') + event.reward + ' · ' + (event.clean ? 'Clean completion' : 'Incomplete'))
        add(critic, 'div', 'Execution reward · Task accuracy unmeasured', 'ni-note')
        for (const q of event.changes) {
          add(critic, 'div', `Q[${q.state}] ${label(q.arm)} · ${q.before.toFixed(3)} → ${q.after.toFixed(3)}`)
        }
        if (!event.changes.length) add(critic, 'div', 'No Q-value changes')
      } else add(critic, 'div', i === end && !running ? 'No reward recorded' : 'Awaiting episode end')
      add(layer('L6 · Context compaction', event === policy && policy.folded > 0), 'div', `${policy.folded} folded · ${policy.reclaimed} bytes reclaimed`)
    }
    back.onclick = () => draw(+range.value - 1)
    next.onclick = () => draw(+range.value + 1)
    range.oninput = () => draw(+range.value)
    follow.onclick = () => draw(null)
    draw(cursor)
    if (focus?.startsWith('neural-')) document.getElementById(focus)?.focus({preventScroll:true})
  }
}
