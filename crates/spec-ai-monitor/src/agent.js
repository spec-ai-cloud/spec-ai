(() => {
  const panel = document.getElementById('agent')
  const key = panel.dataset.key
  delete panel.dataset.key
  const mobile = matchMedia('(max-width:950px)')
  const $ = id => document.getElementById(id)
  // Only static markup goes through the HTML parser. All conversation data uses text nodes.
  panel.innerHTML = `
    <button id="chat-toggle" class="active">Open agent</button>
    <div id="chat-grip"></div>
    <div class="row"><strong class="grow">Agent</strong><button id="agent-settings">Settings</button><button id="chat-hide" aria-label="Collapse agent">−</button></div>
    <dialog id="settings-dialog" aria-labelledby="settings-title">
      <form id="settings-form" autocomplete="off">
        <strong id="settings-title">Agent settings</strong>
        <div class="settings-content">
          <div class="row"><strong class="grow">Workspaces</strong><button type="button" id="add-workspace">Add workspace</button></div>
          <div id="workspace-list"></div>
          <div class="row"><strong class="grow">Models</strong><button type="button" id="add-model">Add model</button></div>
          <div id="model-list"></div>
          <label>Blink model or local directory<input required id="blink-model"></label>
          <p class="small muted">Use a trusted provider. The agent sends prompts and tool results to its endpoint. Shell commands run with your OS permissions.</p>
        </div>
        <output class="warn" id="settings-error"></output>
        <div class="row"><span class="grow"></span><button type="button" id="settings-cancel">Cancel</button>
          <button class="active" id="settings-save">Save settings</button></div>
      </form>
    </dialog>
    <label class="row"><span>Workspace</span><select class="grow" id="workspace"></select></label>
    <label class="row"><span>Model</span><select class="grow" id="model"></select></label>
    <label class="row"><span>Planning</span><select class="grow" id="planning">
      <option value="off">Off</option><option value="always">Always</option><option value="selective">Selective</option>
    </select></label>
    <label class="row" title="Boost diagnosis after repeated failures. Applies at the next step in this chat.">
      <span>Neocortex</span><select id="cortex-gain" class="grow" aria-label="Diagnosis gain" disabled>
        <option value="0">Diagnosis gain 0</option><option value="1">Diagnosis gain 1</option>
        <option value="2">Diagnosis gain 2</option><option value="3">Diagnosis gain 3</option>
        <option value="4" selected>Diagnosis gain 4 (default)</option><option value="5">Diagnosis gain 5</option>
        <option value="6">Diagnosis gain 6</option><option value="7">Diagnosis gain 7</option>
        <option value="8">Diagnosis gain 8</option>
      </select>
    </label>
    <div class="row"><button id="chat-new" disabled>+ New chat</button><button id="history">History</button>
      <button id="running" hidden>Running ↗</button></div>
    <div id="chat-history" hidden></div>
    <div id="messages" role="log"></div>
    <output class="warn" id="chat-error"></output>
    <form id="compose">
      <textarea id="draft" disabled aria-label="Prompt" placeholder="Ask the agent…" rows="3"></textarea>
      <div class="row"><span class="small muted grow">Shell commands run with the monitor’s OS permissions.</span>
        <button type="button" id="stop" hidden>■ Stop</button><button class="active" id="send" disabled>Send</button></div>
    </form>`
  const draft = $('draft'), messages = $('messages'), history = $('chat-history')
  const workspace = $('workspace'), model = $('model')
  const error = message => { $('chat-error').textContent = message }
  const action = fn => async event => {
    event?.preventDefault()
    error('')
    try { await fn(event) } catch (e) { error(e.message) }
  }
  function open(visible) {
    document.body.classList.toggle('chat-open', visible)
    localStorage.chatOpen = String(visible)
  }
  open(localStorage.chatOpen ? localStorage.chatOpen === 'true' : !mobile.matches)
  $('chat-toggle').onclick = () => { open(true); draft.focus() }
  $('chat-hide').onclick = () => open(false)
  function resize(width) {
    const px = Math.min(innerWidth * 0.6, Math.max(330, width))
    document.body.style.setProperty('--chat-width', px + 'px')
  }
  resize(Number(localStorage.chatWidth) || 390)
  const grip = $('chat-grip')
  grip.onpointerdown = e => grip.setPointerCapture(e.pointerId)
  grip.onpointermove = e => {
    if (grip.hasPointerCapture(e.pointerId)) {
      localStorage.chatWidth = innerWidth - e.clientX
      resize(Number(localStorage.chatWidth))
    }
  }
  async function api(path, data, method, signal) {
    const response = await fetch('/agent/' + path, {
      method: method || (data ? 'POST' : 'GET'), signal,
      headers: {'X-Agent-Key':key, 'Content-Type':'application/json'},
      body: data ? JSON.stringify(data) : undefined
    })
    if (!response.ok) throw new Error(response.status === 403 ? 'Reload to reconnect to this monitor.' : await response.text())
    return signal ? response : response.json()
  }
  function add(parent, tag, text, cls) {
    const node = document.createElement(tag)
    if (text) node.textContent = text
    if (cls) node.className = cls
    parent.append(node)
    return node
  }
  function markdown(parent, text) {
    const tick = String.fromCharCode(96)
    const sections = text.split(tick.repeat(3))
    sections.forEach((part, i) => {
      if (i % 2) return add(add(parent, 'pre'), 'code', part.replace(/^[\w+-]*\n/, ''))
      for (const line of part.split('\n')) {
        const heading = line.match(/^(#{1,4})\s+/)
        const block = add(parent, heading ? 'h' + heading[1].length : 'div')
        const content = line.slice(heading?.[0].length || 0).replace(/^[-*] /, '• ')
        if (!content) block.append(document.createElement('br'))
        content.split(tick).forEach((fragment, index) => {
          if (index % 2) return add(block, 'code', fragment)
          fragment.split('**').forEach((piece, n) => add(block, n % 2 ? 'strong' : 'span', piece))
        })
      }
    })
  }
  const dialog = $('settings-dialog')
  const fields = {
    workspace: {name:'Name', id:'ID', path:'Absolute directory path'},
    model: {name:'Name', id:'ID', model:'Model', scout_model:'Scout model',
      base_url:'Provider URL', api_key_env:'API key environment variable'}
  }
  function entry(kind, values = {}) {
    const list = $(kind + '-list')
    const group = add(list, 'fieldset')
    const row = add(group,'div','','settings-pair')
    for (const [name, title] of Object.entries(fields[kind])) {
      const label = add(['id','name'].includes(name) ? row : group,'label',title)
      const input = add(label,'input')
      input.name = name
      input.value = values[name] || ''
      input.required = true
      input.spellcheck = false
      if (name === 'base_url') input.type = 'url'
      if (name === 'api_key_env') {
        input.pattern = '[A-Za-z_][A-Za-z0-9_]*'
        add(label,'small','Enter a variable name such as GROQ_API_KEY. Keep the key itself on the server.','muted')
      }
    }
    const remove = add(group,'button','Remove ' + kind)
    remove.type = 'button'
    remove.onclick = () => { group.remove(); updateRemove(list) }
    updateRemove(list)
    return group
  }
  function updateRemove(list) {
    for (const button of list.querySelectorAll('button')) button.hidden = list.childElementCount === 1
  }
  function entries(kind) {
    return Array.from($(kind + '-list').children, group =>
      Object.fromEntries(Array.from(group.querySelectorAll('input'), field => [field.name, field.value.trim()])))
  }
  const editSettings = action(async () => {
    const saved = await api('settings')
    $('settings-error').textContent = ''
    $('blink-model').value = saved.agent.blink_model
    for (const kind of ['workspace','model']) {
      $(kind + '-list').replaceChildren()
      for (const values of saved[kind + 's']) entry(kind, values)
      $('add-' + kind).onclick = () => entry(kind).querySelector('input').focus()
    }
    dialog.showModal()
  })
  $('agent-settings').onclick = editSettings
  $('settings-cancel').onclick = () => dialog.close()
  $('settings-form').onsubmit = async event => {
    event.preventDefault()
    $('settings-save').disabled = true
    try {
      await api('settings', {agent:{blink_model:$('blink-model').value.trim()},
        workspaces:entries('workspace'), models:entries('model')})
      dialog.close()
      error('')
      await initialize()
    } catch (e) {
      if (dialog.open) $('settings-error').textContent = e.message
      else error(e.message)
    } finally { $('settings-save').disabled = false }
  }
  let id, controller, active, available, submitting = false
  const path = () => 'sessions/' + id
  const draftKey = () => 'draft-' + (id || 'new')
  draft.oninput = () => sessionStorage.setItem(draftKey(), draft.value)
  const gain = $('cortex-gain')
  gain.onchange = action(async () => {
    const current = id
    gain.disabled = true
    try {
      await api(path() + '/cortex', {gain: Number(gain.value)})
    } catch (e) {
      if (current === id) gain.value = gain.dataset.saved
      throw e
    } finally { if (current === id) gain.disabled = false }
  })
  function controls() {
    $('stop').hidden = !active || active !== id
    $('send').hidden = !$('stop').hidden
    $('send').disabled = submitting || !!active || !available
    $('running').hidden = !active || active === id
    $('chat-new').disabled = draft.disabled
  }
  const sources = {
    prompt: ['Your prompt', 'purple'],
    system: ['System & workspace', 'blue'],
    history: ['Chat history', 'cyan'],
    context: ['Added context & instructions', 'yellow'],
    schemas: ['Tool definitions', 'green'],
    assistant: ['Assistant & calls', 'red'],
    results: ['Tool results', 'fg-secondary']
  }
  const fmt = n => n.toLocaleString()
  function showContext(article, span) {
    const a = span.attributes
    const input = a['gen_ai.usage.input_tokens']
    const output = a['gen_ai.usage.output_tokens']
    const cached = a['gen_ai.usage.cached_tokens']
    const reasoning = a['gen_ai.usage.reasoning_tokens']
    const sizes = a['spec_ai.context.bytes'] || {}
    const rows = Object.entries(sizes).filter(([key]) => Object.hasOwn(sources, key))
    const total = rows.reduce((sum, [, bytes]) => sum + bytes, 0)
    if (!total && !input && !output) return
    const panel = add(article, 'div', '', 'context-panel')
    const head = add(panel, 'div', '', 'context-head')
    const tokens = input || Math.ceil(total / 4)
    add(head, 'strong', (input ? '' : '≈') + fmt(tokens) + ' input tokens')
    if (cached) add(head, 'span', fmt(cached) + ' cached within input')
    if (output != null) {
      add(head, 'strong', fmt(output) + ' output')
      add(head, 'span', reasoning == null ? 'Reasoning count unavailable' : fmt(reasoning) + ' reasoning within output')
    }
    else add(head, 'span', span.outcome === 'running' ? 'Awaiting usage…' : 'Usage unavailable')
    if (!total) return
    const bar = add(panel, 'div', '', 'context-bar')
    bar.setAttribute('aria-hidden', 'true')
    const legend = add(panel, 'div', '', 'context-legend')
    let seen = 0
    for (const [key, bytes] of rows.sort((a,b) => b[1] - a[1])) {
      const [label, color] = sources[key]
      const segment = add(bar, 'span')
      segment.style.flexGrow = bytes
      segment.style.background = 'var(--' + color + ')'
      const estimate = Math.round((seen + bytes) * tokens / total) - Math.round(seen * tokens / total)
      seen += bytes
      const row = add(legend, 'span')
      add(row, 'i').style.background = segment.style.background
      add(row, 'span', label)
      add(row, 'b', estimate ? '≈' + fmt(estimate) : '<1')
      row.title = segment.title = label + ' · ' + fmt(bytes) + ' bytes'
    }
    add(panel, 'div', input
      ? 'Input split estimated by byte share. Totals from provider.'
      : 'Input estimated at 4 bytes per token.', 'context-note')
  }
  function render(state) {
    if (state.id !== id) return
    gain.dataset.saved = String(state.cortex_gain)
    if (!gain.disabled) gain.value = gain.dataset.saved
    active = state.active
    available = state.available
    controls()
    const bottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 32
    const scroll = messages.scrollTop
    messages.replaceChildren()
    if (!available) add(messages,'div','Read only. Unavailable configuration for ' + state.workspace + ' / ' + state.model,'warn')
    if (!state.turns.length) add(messages,'div','Ask a question or describe a change to make in this workspace.','muted')
    for (const turn of state.turns) {
      const article = add(messages, 'article')
      add(article,'div','You','speaker')
      add(article,'div',turn.prompt,'question')
      add(article,'div','Agent','speaker')
      const exhausted = turn.status === 'tool_use_failed_exhausted'
      const plan = turn.spans[0].attributes['spec_ai.planning']
      const missingPlanUsage = plan && ['failed','timeout','cancelled'].includes(plan.status)
      if (plan) add(article,'div',[
        'Plan (' + plan.mode + ')', plan.steps.join(' → ') || plan.status,
        plan.elapsed_ms + ' ms', missingPlanUsage ? 'usage unavailable' : plan.usage.total_tokens + ' tokens'
      ].join(' · '),'activity')
      const lastInference = exhausted && turn.spans.findLast(s => s.name === 'gen_ai.client.infer')
      for (const span of turn.spans.slice(1)) {
        if (span.name === 'agent.turn.outcome') continue
        const attrs = span.attributes
        let label = span.name
        if (attrs.tool_name) label = attrs.tool_name + ' ' + (attrs.detail || '')
        if (attrs.exit_code != null) label += ' · exit ' + attrs.exit_code
        if (attrs['gen_ai.request.model']) label = 'Inference · ' + attrs['gen_ai.request.model']
        if (attrs['spec_ai.edit.verified']) label += ' · File bytes verified'
        if (attrs.failure_reason) label += ' · ' + attrs.failure_reason
        else if (span === lastInference || attrs['gen_ai.response.finish_reasons'] === 'tool_use_failed') label += ' · Tool call rejected'
        const icon = span.outcome === 'running' ? '◉' : span.outcome === 'ok' ? '✓' : '×'
        add(article,'div',icon + ' ' + attrs.step + ' · ' + label,'activity')
        if (span.name === 'gen_ai.client.infer') showContext(article, span)
      }
      if (turn.answer) markdown(add(article,'div','','answer'), turn.answer)
      if (turn.files.length) add(article,'div','Changed ' + turn.files.join(', '),'small')
      const info = add(article,'div','','row info')
      const incomplete = missingPlanUsage || turn.spans.some(s => s.name === 'gen_ai.client.infer' && s.outcome === 'error' && s.attributes['gen_ai.usage.input_tokens'] == null)
      const usage = fmt(turn.usage.total_tokens) + (incomplete ? ' reported tokens · usage incomplete' : ' tokens')
      add(info,'span',turn.status + ' · ' + usage,exhausted || turn.status === 'edit_failed' ? 'warn' : 'small muted')
      add(info,'button','View trace').onclick = action(async () => {
        await api(path() + '/trace', {trace_id:turn.spans[0].traceId})
        if (mobile.matches) open(false)
      })
    }
    messages.scrollTop = bottom ? messages.scrollHeight : scroll
  }
  async function listen(url, signal) {
    while (!signal.aborted) {
      try {
        const response = await api(url + '/stream', null, 'GET', signal)
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
        let buffer = ''
        while (true) {
          const {done, value} = await reader.read()
          if (done) break
          buffer += value
          const lines = buffer.split('\n')
          buffer = lines.pop()
          for (const line of lines) if (line.startsWith('data:')) render(JSON.parse(line.slice(5)))
        }
      } catch (e) {
        if (signal.aborted) return
        error(e.message)
      }
      await new Promise(resolve => setTimeout(resolve, 1500))
    }
  }
  function loading() {
    draft.disabled = true
    $('send').disabled = true
    $('chat-new').disabled = workspace.disabled = model.disabled = true
  }
  function ready() {
    draft.disabled = workspace.disabled = model.disabled = false
    controls()
  }
  async function select(next) {
    loading()
    controller?.abort()
    gain.disabled = true
    gain.value = 4
    id = next
    localStorage.chatId = next || ''
    history.hidden = true
    draft.value = sessionStorage.getItem(draftKey()) || ''
    messages.replaceChildren()
    if (!id) {
      add(messages,'div','Ask a question or describe a change to make in this workspace.','muted')
      available = true
      active = null
      ready()
      return
    }
    const state = await api(path())
    if (id !== next) return
    gain.disabled = false
    workspace.value = state.workspace
    model.value = state.model
    if (workspace.selectedIndex < 0) workspace.selectedIndex = 0
    if (model.selectedIndex < 0) model.selectedIndex = 0
    render(state)
    ready()
    controller = new AbortController()
    listen(path(), controller.signal)
  }
  async function create() {
    loading()
    try {
      const record = await api('sessions', {workspace:workspace.value, model:model.value})
      await select(record.id)
    } finally { ready() }
  }
  $('chat-new').onclick = workspace.onchange = model.onchange = action(create)
  $('running').onclick = action(() => select(active))
  $('history').onclick = action(async () => {
    history.hidden = !history.hidden
    if (history.hidden) return
    const result = await api('sessions')
    history.replaceChildren()
    for (const item of result.sessions) {
      const row = add(history,'div','','row')
      add(row,'button',(result.active === item.id ? '◉ ' : '') + (item.title || 'New chat') + ' · ' + item.workspace + ' / ' + item.model,'grow').onclick = action(() => select(item.id))
      const del = add(row,'button','Delete')
      del.disabled = result.active === item.id
      del.onclick = action(async () => {
        if (!confirm('Delete this conversation?')) return
        await api('sessions/' + item.id, null, 'DELETE')
        sessionStorage.removeItem('draft-' + item.id)
        row.remove()
        if (item.id === id) await select((await api('sessions')).sessions[0]?.id)
      })
    }
    if (!result.sessions.length) add(history,'div','No conversations yet','muted')
  })
  $('stop').onclick = action(() => api(path() + '/cancel', {}))
  $('compose').onsubmit = action(async () => {
    const prompt = draft.value
    if (!prompt.trim() || submitting || active || !available) return
    submitting = true
    controls()
    try {
      if (!id) {
        await create()
        sessionStorage.removeItem('draft-new')
        draft.value = prompt
        draft.oninput()
      }
      const current = id
      await api(path() + '/prompt', {prompt, planning: $('planning').value})
      if (id === current && draft.value === prompt) { draft.value = ''; draft.oninput(); draft.focus() }
    } finally { submitting = false; controls() }
  })
  draft.onkeydown = e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('compose').requestSubmit() }
  }
  async function initialize() {
    const config = await api('config')
    workspace.replaceChildren()
    model.replaceChildren()
    for (const item of config.workspaces) workspace.add(new Option(item.name,item.id))
    for (const item of config.models) model.add(new Option(item.name,item.id))
    const list = await api('sessions')
    await select(list.sessions.find(s => s.id === localStorage.chatId)?.id || list.active || list.sessions[0]?.id)
  }
  action(initialize)()
})()
