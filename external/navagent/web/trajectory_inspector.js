// All three series come from the same image-stamped policy display frame.
function createTrajectoryInspector(doc) {
  const MAX_HISTORY = 200;
  const series = [
    {key: 'goal_xy', name: 'Input route / hint', width: 2, color: '#8a5500', dash: [6, 4]},
    {key: 'past_poses', name: 'Input past poses', width: 4, color: '#7950a5', dash: [2, 3]},
    {key: 'waypoints', name: 'Output poses', width: 4, color: '#007b80', dash: []},
  ];
  const byId = id => doc.getElementById(id);
  const plot = byId('trajectoryPlot');
  const selector = byId('trajectorySeries');
  const pauseButton = byId('trajectoryPause');
  const historySelect = byId('trajectoryHistory');
  const copyButton = byId('trajectoryCopy');
  const summary = byId('trajectorySummary');
  const stamp = byId('trajectoryStamp');
  const allTables = byId('trajectoryAllTables');
  const singleTableWrap = byId('trajectorySingleTable');
  const collapseBody = byId('trajectoryBody');
  const rawAgent = byId('trajectoryRawAgent');
  const rawJson = byId('trajectoryRawJson');
  const rawJsonToggle = byId('trajectoryRawJsonToggle');
  const history = [];
  let latest, displayed;
  let paused = false;

  function stripLargeBlobs(value) {
    if (Array.isArray(value)) return value.map(stripLargeBlobs);
    if (value && typeof value === 'object') {
      const out = {};
      for (const [k, v] of Object.entries(value)) {
        if ((k === 'data' || k === 'image_url' || k === 'signature' || k === 'encrypted_content') &&
            typeof v === 'string' && v.length > 256) {
          out[k] = `<${k}: ${v.length} chars>`;
        } else {
          out[k] = stripLargeBlobs(v);
        }
      }
      return out;
    }
    return value;
  }

  function makePre(text) {
    const pre = doc.createElement('pre');
    pre.className = 'mb-1 p-2 bg-white border rounded font-monospace';
    pre.style.whiteSpace = 'pre-wrap';
    pre.style.wordBreak = 'break-word';
    pre.style.fontSize = '0.78rem';
    pre.textContent = text;
    return pre;
  }

  function makeDetails(title, contentEl, open = false) {
    const details = doc.createElement('details');
    details.className = 'mb-2';
    details.open = open;
    const sum = doc.createElement('summary');
    sum.className = 'fw-semibold';
    sum.style.cursor = 'pointer';
    sum.textContent = title;
    details.append(sum, contentEl);
    return details;
  }

  function renderContentBlocks(blocks, container) {
    if (!Array.isArray(blocks)) return;
    let imgRow = null;
    for (const block of blocks) {
      if (!block || typeof block !== 'object') continue;
      if (block.type === 'text' || block.type === 'input_text') {
        imgRow = null;
        container.append(makePre(String(block.text || '')));
      } else if (block.type === 'image' || block.type === 'input_image') {
        if (!imgRow) {
          imgRow = doc.createElement('div');
          imgRow.className = 'd-flex flex-wrap gap-2 mb-2';
          container.append(imgRow);
        }
        const img = doc.createElement('img');
        img.className = 'border rounded';
        img.style.maxHeight = '120px';
        img.style.width = 'auto';
        if (block.image_url) {
          img.src = block.image_url;
        } else if (block.source && block.source.data) {
          img.src = `data:${block.source.media_type || 'image/jpeg'};base64,${block.source.data}`;
        } else if (block.data) {
          img.src = `data:${block.mime_type || 'image/jpeg'};base64,${block.data}`;
        }
        img.alt = 'Agent input view';
        imgRow.append(img);
      } else {
        imgRow = null;
        container.append(makePre(JSON.stringify(stripLargeBlobs(block), null, 2)));
      }
    }
  }

  function fetchTrajectory(entry) {
    if (!entry || entry.agent_trajectory || entry._fetching || !entry.query_hash) return;
    if (typeof fetch !== 'function') return;
    entry._fetching = true;
    fetch(`/navagent/trajectory?hash=${encodeURIComponent(entry.query_hash)}`, {cache: 'no-store'})
      .then(res => (res.ok ? res.json() : null))
      .then(data => {
        if (data && data.agent_trajectory && typeof data.agent_trajectory === 'object') {
          entry.agent_trajectory = data.agent_trajectory;
        }
      })
      .catch(() => {})
      .finally(() => {
        entry._fetching = false;
        if (displayed === entry) renderRawAgent();
      });
  }

  function renderRawAgent() {
    if (!rawAgent) return;
    const traj = displayed?.agent_trajectory;
    if (!traj) {
      if (displayed && displayed.query_hash && displayed._fetching) {
        rawAgent.textContent = 'Loading full agent trajectory…';
        if (rawJson) rawJson.hidden = true;
        return;
      }
      if (displayed && (displayed.thinking_text || displayed.motion_text)) {
        rawAgent.replaceChildren();
        const meta = doc.createElement('div');
        meta.className = 'mb-2 text-muted';
        meta.textContent =
          `Provider: ${displayed.provider || '?'} · Model: ${displayed.model || '?'}` +
          (displayed.cache_hit ? ' · cache hit' : '');
        rawAgent.append(meta);
        if (displayed.thinking_text) {
          rawAgent.append(makeDetails('Thinking', makePre(displayed.thinking_text), true));
        }
        if (displayed.motion_text) {
          rawAgent.append(makeDetails('Motion summary', makePre(displayed.motion_text), true));
        }
        if (rawJson) rawJson.hidden = true;
        return;
      }
      rawAgent.textContent = displayed
        ? 'No raw agent_trajectory in this frame (local MEMO or older server).'
        : 'Waiting for an agent prediction';
      if (rawJson) rawJson.hidden = true;
      return;
    }
    rawAgent.replaceChildren();

    const meta = doc.createElement('div');
    meta.className = 'mb-2 text-muted';
    const modelLabel = traj.served_model ? `${traj.model} (served: ${traj.served_model})` : traj.model;
    meta.textContent = `Provider: ${traj.provider} · Model: ${modelLabel} · Turns: ${(traj.turns || []).length}` +
      (displayed.cache_hit ? ' · cache hit' : '') +
      (traj.url ? ` · ${traj.url}` : '');
    rawAgent.append(meta);

    if (traj.system_instruction) {
      rawAgent.append(makeDetails('System instruction', makePre(traj.system_instruction), false));
    }
    const reqConfig = traj.request_config || traj.generation_config;
    if (traj.tools || reqConfig) {
      rawAgent.append(makeDetails(
        'Tools & request config',
        makePre(JSON.stringify({request_config: reqConfig, tools: traj.tools}, null, 2)),
        false
      ));
    }

    const inputWrap = doc.createElement('div');
    inputWrap.className = 'mt-1';
    for (const msg of (traj.initial_input || [])) {
      const blocks = msg.content || msg.parts;
      if (Array.isArray(blocks)) {
        renderContentBlocks(blocks, inputWrap);
      } else {
        inputWrap.append(makePre(JSON.stringify(stripLargeBlobs(msg), null, 2)));
      }
    }
    rawAgent.append(makeDetails('Input sent to agent (images + observation prompt)', inputWrap, true));

    for (const turn of (traj.turns || [])) {
      const turnWrap = doc.createElement('div');
      turnWrap.className = 'mt-1';
      const ms = Number.isFinite(turn.duration_ms) ? `${turn.duration_ms.toFixed(0)} ms` : '? ms';
      if (turn.tool_call) {
        const callTitle = doc.createElement('div');
        callTitle.className = 'fw-semibold text-primary mb-1';
        callTitle.textContent = `Tool call: ${turn.tool_call.name}(...)`;
        turnWrap.append(callTitle, makePre(JSON.stringify(turn.tool_call, null, 2)));
      }
      if (turn.tool_result) {
        const resTitle = doc.createElement('div');
        resTitle.className = 'fw-semibold text-secondary mb-1';
        resTitle.textContent = 'Tool result';
        const resWrap = doc.createElement('div');
        renderContentBlocks(turn.tool_result, resWrap);
        turnWrap.append(resTitle, resWrap);
      }
      turnWrap.append(makeDetails(
        'Raw provider response JSON',
        makePre(JSON.stringify(stripLargeBlobs(turn.raw_response), null, 2)),
        true
      ));
      rawAgent.append(makeDetails(`Turn ${turn.turn} output (${ms})`, turnWrap, true));
    }

    if (rawJson && rawJsonToggle) {
      rawJson.hidden = !rawJsonToggle.checked;
      if (rawJsonToggle.checked) {
        rawJson.textContent = JSON.stringify(stripLargeBlobs(traj), null, 2);
      }
    }
  }

  selector.add(new Option('All (input + output)', 'all'));
  for (const trace of series) {
    const label = doc.createElement('label');
    const check = doc.createElement('input');
    check.type = 'checkbox';
    check.checked = true;
    check.style.accentColor = trace.color;
    check.onchange = draw;
    trace.check = check;
    label.style.color = trace.color;
    label.append(check, ' ' + trace.name);
    byId('trajectoryLayers').append(label);
    selector.add(new Option(trace.name, trace.key));
  }
  selector.value = 'all';
  selector.onchange = renderTable;

  function buildTableContent(trace, thead, tbody) {
    const rows = displayed?.[trace.key];
    const timed = trace.width === 4 && Number.isFinite(displayed?.dt) && displayed.dt > 0;
    const columns = ['#', ...(timed ? ['t (s)'] : []), 'x (m)', 'y (m)'];
    if (trace.width === 4) columns.push('z (m)', 'yaw (rad)');
    const header = doc.createElement('tr');
    for (const name of columns) {
      const th = doc.createElement('th');
      th.scope = 'col';
      th.textContent = name;
      header.append(th);
    }
    thead.replaceChildren(header);
    tbody.replaceChildren();
    if (!rows) {
      const td = tbody.insertRow().insertCell();
      td.colSpan = columns.length;
      td.textContent = displayed ? 'Unavailable in this frame' : 'Waiting for a prediction';
      return;
    }
    rows.forEach((point, i) => {
      const row = tbody.insertRow();
      row.insertCell().textContent = i + 1;
      if (timed) {
        const step = trace.key === 'past_poses' ? i - rows.length : i + 1;
        row.insertCell().textContent = Number((step * displayed.dt).toPrecision(8));
      }
      for (const value of point) {
        row.insertCell().textContent = Number.isFinite(value) ? Number(value.toPrecision(6)) : String(value);
      }
    });
  }

  function renderTable() {
    if (selector.value === 'all' && allTables && singleTableWrap) {
      singleTableWrap.hidden = true;
      allTables.hidden = false;
      allTables.replaceChildren();
      for (const trace of series) {
        const rows = displayed?.[trace.key];
        const block = doc.createElement('div');
        block.className = 'mb-3';
        const title = doc.createElement('div');
        title.className = 'small fw-semibold mb-1';
        title.style.color = trace.color;
        title.textContent = trace.name + (rows ? ` (${rows.length} poses)` : '');
        const wrap = doc.createElement('div');
        wrap.className = 'table-responsive';
        const table = doc.createElement('table');
        table.className = 'table table-sm table-bordered small text-nowrap mb-0';
        const thead = doc.createElement('thead');
        thead.className = 'table-light';
        const tbody = doc.createElement('tbody');
        tbody.className = 'font-monospace';
        buildTableContent(trace, thead, tbody);
        table.append(thead, tbody);
        wrap.append(table);
        block.append(title, wrap);
        allTables.append(block);
      }
      return;
    }
    if (allTables && singleTableWrap) {
      allTables.hidden = true;
      singleTableWrap.hidden = false;
    }
    const trace = series.find(item => item.key === selector.value) || series[2];
    buildTableContent(trace, byId('trajectoryColumns'), byId('trajectoryRows'));
  }

  function draw() {
    const width = plot.clientWidth, height = plot.clientHeight;
    if (!width || !height) return;
    const dpr = window.devicePixelRatio || 1;
    plot.width = Math.round(width * dpr);
    plot.height = Math.round(height * dpr);
    const ctx = plot.getContext('2d');
    ctx.scale(dpr, dpr);
    const visible = series.filter(trace => trace.check.checked && displayed?.[trace.key]);
    let maxX = 0.25, maxY = 0.25;
    for (const trace of visible) {
      for (const [x, y] of displayed[trace.key]) {
        maxX = Math.max(maxX, Math.abs(x));
        maxY = Math.max(maxY, Math.abs(y));
      }
    }
    const scale = Math.min((height / 2 - 25) / maxX, (width / 2 - 30) / maxY);
    const originX = width / 2, originY = height / 2;
    ctx.strokeStyle = '#ccd1d5';
    ctx.beginPath();
    ctx.moveTo(originX, 16); ctx.lineTo(originX, height - 12);
    ctx.moveTo(6, originY); ctx.lineTo(width - 6, originY);
    ctx.stroke();
    ctx.font = '12px system-ui';
    ctx.fillStyle = '#495057';
    ctx.fillText('↑ x forward', originX + 6, 14);
    ctx.fillText('← y left', 4, originY - 6);
    if (visible.length) {
      const metres = 10 ** Math.floor(Math.log10(65 / scale));
      const length = metres * scale;
      ctx.fillRect(6, height - 8, length, 2);
      ctx.fillText(metres + ' m', 6, height - 13);
    }
    for (const trace of visible) {
      const points = displayed[trace.key];
      ctx.strokeStyle = ctx.fillStyle = trace.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(trace.dash);
      ctx.beginPath();
      points.forEach(([x, y], i) => {
        const u = originX - y * scale, v = originY - x * scale;
        if (i === 0) ctx.moveTo(u, v);
        else ctx.lineTo(u, v);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      for (const [x, y, , yaw] of points) {
        const u = originX - y * scale, v = originY - x * scale;
        ctx.beginPath();
        ctx.arc(u, v, 2.5, 0, 2 * Math.PI);
        ctx.fill();
        if (yaw !== undefined) {
          ctx.beginPath();
          ctx.moveTo(u, v);
          ctx.lineTo(u - 9 * Math.sin(yaw), v - 9 * Math.cos(yaw));
          ctx.stroke();
        }
      }
    }
    ctx.strokeStyle = '#212529';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(originX, originY, 4, 0, 2 * Math.PI);
    ctx.stroke();
  }

  function updateSummary() {
    if (!summary || !latest) return;
    const parts = [];
    if (latest.goal_xy) parts.push(`${latest.goal_xy.length} route`);
    if (latest.past_poses) parts.push(`${latest.past_poses.length} past`);
    if (latest.waypoints) parts.push(`${latest.waypoints.length} output`);
    summary.textContent = `Step #${latest.seq} · Obs ${Number(latest.stamp).toFixed(2)} s` +
      (parts.length ? ` · ${parts.join(' / ')}` : '');
  }

  function renderHistoryOptions() {
    if (!historySelect) return;
    const selectedSeq = displayed?.seq;
    historySelect.replaceChildren();
    for (let i = history.length - 1; i >= 0; i--) {
      const item = history[i];
      const label = `#${item.seq}` + (i === history.length - 1 ? ' (latest)' : '') +
        ` · ${Number(item.stamp).toFixed(2)}s` + (item.task ? ` · ${item.task.slice(0, 24)}` : '');
      historySelect.add(new Option(label, String(item.seq)));
    }
    if (selectedSeq !== undefined) historySelect.value = String(selectedSeq);
    historySelect.disabled = history.length === 0;
  }

  function render() {
    if (!displayed) {
      renderRawAgent();
      renderTable();
      return;
    }
    const taskPart = displayed.task ? ` · "${displayed.task}"` : '';
    stamp.textContent = (paused ? 'Paused · ' : '') + `Step #${displayed.seq} · Observation ` +
      displayed.stamp + ' s · Robot at (0, 0) · Short lines show heading' + taskPart;
    renderRawAgent();
    renderTable();
    draw();
  }

  if (rawJsonToggle) {
    rawJsonToggle.onchange = renderRawAgent;
  }

  pauseButton.onclick = () => {
    paused = !paused;
    pauseButton.textContent = paused ? 'Resume inspector' : 'Pause inspector';
    if (!paused && latest) {
      displayed = latest;
      if (historySelect) historySelect.value = String(latest.seq);
    }
    render();
  };

  if (historySelect) {
    historySelect.onchange = () => {
      const chosen = history.find(item => String(item.seq) === historySelect.value);
      if (!chosen) return;
      displayed = chosen;
      const isLatest = latest && chosen.seq === latest.seq;
      paused = !isLatest;
      pauseButton.textContent = paused ? 'Resume inspector' : 'Pause inspector';
      render();
    };
  }

  if (copyButton) {
    copyButton.onclick = async () => {
      if (!displayed) return;
      const payload = {
        step: displayed.seq,
        image_stamp: displayed.stamp,
        pose_dt_s: displayed.dt,
        task: displayed.task || '',
        goal_xy: displayed.goal_xy || null,
        past_poses: displayed.past_poses || null,
        waypoints: displayed.waypoints || null,
        agent_trajectory: displayed.agent_trajectory ? stripLargeBlobs(displayed.agent_trajectory) : null,
      };
      try {
        await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
        copyButton.textContent = 'Copied!';
        setTimeout(() => { copyButton.textContent = 'Copy JSON'; }, 1200);
      } catch {
        copyButton.textContent = 'Copy failed';
        setTimeout(() => { copyButton.textContent = 'Copy JSON'; }, 1200);
      }
    };
  }

  if (collapseBody) {
    collapseBody.addEventListener('shown.bs.collapse', draw);
  }
  new ResizeObserver(draw).observe(plot);
  renderRawAgent();
  renderTable();

  let seq = 0;
  return {
    update(frame) {
      seq += 1;
      const entry = {
        seq,
        stamp: frame.image_stamp,
        dt: frame.pose_dt_s,
        task: typeof frame.task === 'string' ? frame.task : '',
        provider: typeof frame.provider === 'string' ? frame.provider : '',
        model: typeof frame.model === 'string' ? frame.model : '',
        query_hash: typeof frame.query_hash === 'string' ? frame.query_hash : '',
        cache_hit: frame.cache_hit === true,
        thinking_text: typeof frame.thinking_text === 'string' ? frame.thinking_text : '',
        motion_text: typeof frame.motion_text === 'string' ? frame.motion_text : '',
        agent_trajectory: frame.agent_trajectory && typeof frame.agent_trajectory === 'object'
          ? frame.agent_trajectory
          : null,
        _fetching: false,
      };
      if (!entry.agent_trajectory && entry.query_hash) {
        fetchTrajectory(entry);
      }
      for (const trace of series) {
        const rows = frame[trace.key];
        if (Array.isArray(rows) && rows.length && rows.every(row =>
          Array.isArray(row) && row.length === trace.width && row.every(Number.isFinite))) {
          entry[trace.key] = rows;
        }
      }
      latest = entry;
      history.push(entry);
      if (history.length > MAX_HISTORY) history.shift();
      pauseButton.disabled = false;
      if (copyButton) copyButton.disabled = false;
      updateSummary();
      if (!paused) displayed = latest;
      renderHistoryOptions();
      if (!paused) render();
    },
    reset() {
      history.length = 0;
      latest = undefined;
      displayed = undefined;
      seq = 0;
      paused = false;
      pauseButton.textContent = 'Pause inspector';
      pauseButton.disabled = true;
      if (copyButton) copyButton.disabled = true;
      if (historySelect) {
        historySelect.replaceChildren();
        historySelect.disabled = true;
      }
      if (summary) summary.textContent = 'Waiting for a policy observation';
      stamp.textContent = 'Waiting for a policy observation';
      if (rawJson) {
        rawJson.textContent = '';
        rawJson.hidden = true;
      }
      const ctx = plot.getContext('2d');
      ctx.clearRect(0, 0, plot.width, plot.height);
      renderRawAgent();
      renderTable();
      draw();
    },
  };
}
